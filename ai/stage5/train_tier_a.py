"""Fine-tune `vinai/phobert-base-v2` sequence classifier for Stage 5 Tier-A filtering (T19)."""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.stage5.calibration import (  # noqa: E402
    build_calibration_report,
    calibrate_threshold_for_recall,
    compute_roc_auc,
    render_markdown_report,
)
from ai.stage5.data import TextSegmenter, assert_no_post_overlap, load_claim_split, load_tokenizer  # noqa: E402

log = logging.getLogger("stage5.train_tier_a")


def _encode_split(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    segmenter: TextSegmenter,
    *,
    max_length: int,
) -> list[dict[str, Any]]:
    encoded: list[dict[str, Any]] = []
    for row in rows:
        seg_text = segmenter.segment(row["input_text"])
        tok = tokenizer(
            seg_text,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        encoded.append({
            "input_ids": tok["input_ids"],
            "attention_mask": tok["attention_mask"],
            "label": int(row["label_id"]),
        })
    return encoded


def _predict_probs(model: Any, encoded_rows: list[dict[str, Any]], *, pad_id: int, device: Any, batch_size: int) -> list[float]:
    import torch

    model.eval()
    probs: list[float] = []
    with torch.no_grad():
        for start in range(0, len(encoded_rows), batch_size):
            batch = encoded_rows[start : start + batch_size]
            max_len = max(len(x["input_ids"]) for x in batch)
            input_ids = [x["input_ids"] + [pad_id] * (max_len - len(x["input_ids"])) for x in batch]
            attn_mask = [x["attention_mask"] + [0] * (max_len - len(x["attention_mask"])) for x in batch]
            logits = model(
                input_ids=torch.tensor(input_ids, dtype=torch.long, device=device),
                attention_mask=torch.tensor(attn_mask, dtype=torch.long, device=device),
            ).logits
            batch_probs = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().tolist()
            probs.extend(float(p) for p in batch_probs)
    return probs


def _write_predictions_jsonl(
    path: Path,
    rows: list[dict[str, Any]],
    probs: list[float],
    threshold: float,
) -> None:
    lines: list[str] = []
    for row, prob in zip(rows, probs):
        p = float(prob)
        lines.append(
            json.dumps(
                {
                    "post_id": row["post_id"],
                    "claim_id": row["claim_id"],
                    "label": row.get("label"),
                    "label_id": int(row["label_id"]),
                    "p_flag": round(p, 6),
                    "pred_label_id": 1 if p >= threshold else 0,
                    "threshold_tau": round(float(threshold), 6),
                },
                ensure_ascii=False,
            )
            + "\n"
        )
    path.write_text("".join(lines), encoding="utf-8")


def train_tier_a(
    *,
    train_path: Path,
    dev_path: Path,
    test_path: Path | None,
    out_dir: Path,
    model_name: str = "vinai/phobert-base-v2",
    segmentation: str = "vncorenlp",
    segmenter_dir: Path | None = None,
    include_context: bool = True,
    max_length: int = 192,
    epochs: int = 6,
    batch_size: int = 16,
    grad_accum: int = 1,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    pos_weight: str = "auto",
    target_recall: float = 0.95,
    seed: int = 42,
    fp16: bool = False,
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    train_path = Path(train_path).resolve()
    dev_path = Path(dev_path).resolve()
    test_path = Path(test_path).resolve() if test_path else None
    out_dir = Path(out_dir).resolve()
    segmenter_dir = Path(segmenter_dir).resolve() if segmenter_dir else None

    train_rows = load_claim_split(train_path, include_context=include_context)
    dev_rows = load_claim_split(dev_path, include_context=include_context)
    test_rows = load_claim_split(test_path, include_context=include_context) if test_path else []
    assert_no_post_overlap(train_rows, dev_rows, test_rows)

    segmenter = TextSegmenter(mode=segmentation, segmenter_dir=segmenter_dir)
    tokenizer = load_tokenizer(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label={0: "COMPLIANT", 1: "FLAGGED_OR_NEI"},
        label2id={"COMPLIANT": 0, "FLAGGED_OR_NEI": 1},
    )

    # Guard against PhoBERT position embedding overflow (max_position_embeddings=258 -> <=256 tokens)
    safe_max_len = min(max_length, max(16, int(model.config.max_position_embeddings) - 2))
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1)

    train_enc = _encode_split(train_rows, tokenizer, segmenter, max_length=safe_max_len)
    dev_enc = _encode_split(dev_rows, tokenizer, segmenter, max_length=safe_max_len)
    test_enc = _encode_split(test_rows, tokenizer, segmenter, max_length=safe_max_len) if test_rows else []

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    n_pos = sum(1 for r in train_rows if r["label_id"] == 1)
    n_neg = len(train_rows) - n_pos
    if pos_weight == "auto":
        w_pos = round(n_neg / max(1, n_pos), 4)
    else:
        w_pos = float(pos_weight)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, w_pos], dtype=torch.float, device=device))

    grad_accum = max(1, int(grad_accum))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = max(1, (len(train_enc) + batch_size - 1) // batch_size)
    opt_steps_per_epoch = max(1, (steps_per_epoch + grad_accum - 1) // grad_accum)
    total_steps = opt_steps_per_epoch * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(total_steps * 0.1)),
        num_training_steps=total_steps,
    )
    use_amp = bool(fp16 and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_dir.mkdir(parents=True, exist_ok=True)
    best_dir = out_dir / "best_model"
    best_dir.mkdir(parents=True, exist_ok=True)

    dev_y = [int(r["label_id"]) for r in dev_rows]
    best_key = (-1.0, -1.0, -1.0)
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_enc)))
        random.shuffle(order)
        running_loss = 0.0
        batches = 0

        batch_starts = list(range(0, len(order), batch_size))
        num_batches = len(batch_starts)
        optimizer.zero_grad(set_to_none=True)
        for step_idx, start in enumerate(batch_starts):
            idxs = order[start : start + batch_size]
            batch = [train_enc[i] for i in idxs]
            max_len = max(len(x["input_ids"]) for x in batch)
            input_ids = torch.tensor(
                [x["input_ids"] + [pad_id] * (max_len - len(x["input_ids"])) for x in batch],
                dtype=torch.long,
                device=device,
            )
            attn_mask = torch.tensor(
                [x["attention_mask"] + [0] * (max_len - len(x["attention_mask"])) for x in batch],
                dtype=torch.long,
                device=device,
            )
            labels = torch.tensor([x["label"] for x in batch], dtype=torch.long, device=device)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
                raw_loss = loss_fn(logits, labels)
                loss = raw_loss / grad_accum
            scaler.scale(loss).backward()

            if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == num_batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            running_loss += float(raw_loss.detach().cpu())
            batches += 1

        dev_probs = _predict_probs(model, dev_enc, pad_id=pad_id, device=device, batch_size=batch_size * 2)
        auc = compute_roc_auc(dev_y, dev_probs) or 0.0
        cal = calibrate_threshold_for_recall(dev_y, dev_probs, target_recall=target_recall)
        m = cal["selected_metrics"]
        avg_loss = round(running_loss / max(1, batches), 4)

        epoch_stats = {
            "epoch": epoch,
            "train_loss": avg_loss,
            "dev_roc_auc": auc,
            "tau": cal["selected_threshold"],
            "dev_recall": m["recall"],
            "dev_precision": m["precision"],
            "dev_f1": m["f1"],
            "dev_tier_b_escalation_rate": m["tier_b_escalation_rate"],
            "dev_tier_a_resolved_rate": m["tier_a_resolved_rate"],
        }
        history.append(epoch_stats)
        log.info(
            "Epoch %d/%d | loss=%.4f | AUC=%.4f | tau=%.4f | R=%.4f P=%.4f | Tier-A=%.1f%% Tier-B=%.1f%%",
            epoch, epochs, avg_loss, auc, cal["selected_threshold"],
            m["recall"], m["precision"], m["tier_a_resolved_rate"] * 100, m["tier_b_escalation_rate"] * 100,
        )

        # Rank checkpoints by target achievement, Tier-A resolution rate at target recall, ROC-AUC, and F1
        score_key = (1.0 if cal["achieved_target"] else 0.0, m["tier_a_resolved_rate"], auc, m["f1"])
        if score_key > best_key:
            best_key = score_key
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)

    # Evaluate final saved best checkpoint on dev and frozen test
    best_model = AutoModelForSequenceClassification.from_pretrained(best_dir).to(device)
    best_dev_probs = _predict_probs(best_model, dev_enc, pad_id=pad_id, device=device, batch_size=batch_size * 2)
    best_test_probs = (
        _predict_probs(best_model, test_enc, pad_id=pad_id, device=device, batch_size=batch_size * 2)
        if test_enc
        else None
    )

    report = build_calibration_report(
        model_name=model_name,
        segmentation=segmentation,
        dev_rows=dev_rows,
        dev_probs=best_dev_probs,
        test_rows=test_rows if test_rows else None,
        test_probs=best_test_probs,
        target_recall=target_recall,
        extra={
            "seed": seed,
            "grad_accum": grad_accum,
            "batch_size": batch_size,
            "epochs": epochs,
            "lr": lr,
            "train_count": len(train_rows),
            "train_positives": n_pos,
            "train_negatives": n_neg,
            "pos_weight": w_pos,
            "include_context": include_context,
            "max_length": safe_max_len,
            "device": str(device),
            "history": history,
        },
    )

    _write_predictions_jsonl(out_dir / "dev_predictions.jsonl", dev_rows, best_dev_probs, report["threshold_tau"])
    if test_rows and best_test_probs is not None:
        _write_predictions_jsonl(out_dir / "test_predictions.jsonl", test_rows, best_test_probs, report["threshold_tau"])

    (out_dir / "train_config.json").write_text(
        json.dumps(
            {
                "model_name": model_name,
                "seed": seed,
                "segmentation": segmentation,
                "include_context": include_context,
                "max_length": safe_max_len,
                "batch_size": batch_size,
                "grad_accum": grad_accum,
                "epochs": epochs,
                "lr": lr,
                "pos_weight": w_pos,
                "target_recall": target_recall,
                "threshold_tau": report["threshold_tau"],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (out_dir / "calibration_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "calibration_report.md").write_text(
        render_markdown_report(report),
        encoding="utf-8",
    )
    return report


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Fine-tune PhoBERT Tier-A classifier and calibrate tau for Recall >= 0.95 (T19).")
    ap.add_argument("--train", type=Path, default=Path("data/gold_1000/splits_70_15_15/train.jsonl"))
    ap.add_argument("--dev", type=Path, default=Path("data/gold_1000/splits_70_15_15/dev.jsonl"))
    ap.add_argument("--test", type=Path, default=Path("data/gold_1000/splits_70_15_15/test.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("ai/checkpoints/phobert-tier-a-v1.0.0"))
    ap.add_argument("--model-name", default="vinai/phobert-base-v2")
    ap.add_argument("--segmentation", choices=["vncorenlp", "identity"], default="vncorenlp")
    ap.add_argument("--segmenter-dir", type=Path, default=Path("../cache/vncorenlp"))
    ap.add_argument("--no-context", action="store_true", help="Use only claim_text without [platform | category] prefix.")
    ap.add_argument("--max-length", type=int, default=192)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps.")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--pos-weight", default="auto", help="'auto' (neg/pos ratio) or numeric positive class weight.")
    ap.add_argument("--target-recall", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fp16", action="store_true")
    args = ap.parse_args(argv)

    report = train_tier_a(
        train_path=args.train,
        dev_path=args.dev,
        test_path=args.test if args.test and str(args.test).lower() != "none" else None,
        out_dir=args.out_dir,
        model_name=args.model_name,
        segmentation=args.segmentation,
        segmenter_dir=args.segmenter_dir,
        include_context=not args.no_context,
        max_length=args.max_length,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        pos_weight=args.pos_weight,
        target_recall=args.target_recall,
        seed=args.seed,
        fp16=args.fp16,
    )
    print(json.dumps({
        "threshold_tau": report["threshold_tau"],
        "dev_roc_auc": report["dev_roc_auc"],
        "dev_metrics_at_tau": report["dev_metrics_at_tau"],
        "test_metrics_at_tau": report.get("test_metrics_at_tau"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
