"""Fine-tune PhoBERT-base-v2 for Vietnamese PRODUCT & ACTIVE_INGREDIENT NER.

Designed to run on the Linux GPU server (`se363-ner-train` env). Train-time word
segmentation (`py_vncorenlp`) and Rust BPE tokenization (`tokenizer.json`) mirror
`streaming/ner.py:OnnxEngine` so token offsets and BIO decoding align identically.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.ner.constants import (  # noqa: E402
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL_NAME,
    ID2LABEL,
    LABEL2ID,
    LABELS,
    PHOBERT_PAD_ID,
)
from ai.ner.phobert_tokenizer import convert_phobert_tokenizer  # noqa: E402
from streaming.ner import segmented_positions  # noqa: E402

LOG = logging.getLogger(__name__)


def map_encoded_offsets(
    text: str,
    segmented: str,
    raw_offsets: list[tuple[int, int]],
    *,
    use_segmented_positions: bool = True,
) -> list[tuple[int, int] | None]:
    """Map tokenizer offsets on segmented text back to original `text` char spans."""
    positions = segmented_positions(text, segmented) if use_segmented_positions else None
    mapped: list[tuple[int, int] | None] = []
    for start, end in raw_offsets:
        if not 0 <= start <= end <= len(segmented):
            raise ValueError(f"Invalid tokenizer offset {(start, end)}")
        if positions is None:
            mapped.append((start, end) if end > start else None)
        else:
            span = [idx for idx in positions[start:end] if idx is not None]
            mapped.append((span[0], span[-1] + 1) if span else None)
    return mapped


def align_char_entities_to_tokens(
    token_spans: list[tuple[int, int] | None],
    entities: list[dict[str, Any]],
) -> list[int]:
    """Convert char-level entities into token BIO label IDs (`-100` for special tokens)."""
    ordered_entities = sorted(entities, key=lambda item: (item["start"], item["end"]))
    label_ids: list[int] = []
    active_entity_idx: int | None = None

    for span in token_spans:
        if span is None:
            label_ids.append(-100)
            active_entity_idx = None
            continue

        t_start, t_end = span
        matched_idx: int | None = None
        matched_label: str | None = None
        for idx, ent in enumerate(ordered_entities):
            if t_end > ent["start"] and t_start < ent["end"]:
                matched_idx = idx
                matched_label = ent["label"]
                break

        if matched_idx is None or matched_label is None:
            label_ids.append(LABEL2ID["O"])
            active_entity_idx = None
        elif matched_idx == active_entity_idx:
            label_ids.append(LABEL2ID[f"I-{matched_label}"])
        else:
            label_ids.append(LABEL2ID[f"B-{matched_label}"])
            active_entity_idx = matched_idx

    return label_ids


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fin:
        for line in fin:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def _init_segmenter(segmenter_dir: Path | None):
    if segmenter_dir is None:
        return None
    import py_vncorenlp  # noqa: PLC0415

    segmenter_dir = segmenter_dir.resolve()
    segmenter_dir.mkdir(parents=True, exist_ok=True)
    jar_files = list(segmenter_dir.glob("VnCoreNLP-*.jar"))
    wseg_dir = segmenter_dir / "models" / "wordsegmenter"
    if not jar_files or not wseg_dir.is_dir():
        LOG.info("Downloading VnCoreNLP wordsegmenter into %s", segmenter_dir)
        py_vncorenlp.download_model(save_dir=str(segmenter_dir))

    previous = Path.cwd()
    try:
        return py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=str(segmenter_dir), max_heap_size="-Xmx512m")
    finally:
        os.chdir(previous)


def _encode_records(
    records: list[dict[str, Any]],
    fast_tok: Any,
    segmenter: Any,
    *,
    max_tokens: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    examples: list[dict[str, Any]] = []
    stats = {"total": len(records), "kept": 0, "truncated": 0, "skipped_error": 0}

    for rec in records:
        text = rec["text"]
        entities = rec.get("entities", [])
        try:
            segmented = " ".join(segmenter.word_segment(text)) if segmenter is not None else text
            encoded = fast_tok.encode(segmented)
            token_spans = map_encoded_offsets(
                text,
                segmented,
                list(encoded.offsets),
                use_segmented_positions=(segmenter is not None),
            )
            labels = align_char_entities_to_tokens(token_spans, entities)
        except Exception as exc:  # noqa: BLE001
            stats["skipped_error"] += 1
            LOG.debug("Skipped %s due to alignment/segmentation error: %s", rec.get("id"), exc)
            continue

        ids = list(encoded.ids)
        mask = list(encoded.attention_mask)
        if len(ids) > max_tokens:
            stats["truncated"] += 1
            # Keep trailing </s> token ID=2 when clipping long samples
            ids = ids[: max_tokens - 1] + [ids[-1]]
            mask = mask[: max_tokens - 1] + [1]
            labels = labels[: max_tokens - 1] + [-100]

        examples.append({"input_ids": ids, "attention_mask": mask, "labels": labels})
        stats["kept"] += 1

    return examples, stats


def resize_embeddings_if_needed(model: Any, fast_tok: Any, *, torch_mod: Any = None) -> int:
    """Expand model token embeddings to cover all IDs in `tokenizer.json` cleanly."""
    tok_vocab_size = int(fast_tok.get_vocab_size())
    old_vocab_size = int(model.config.vocab_size)
    if tok_vocab_size <= old_vocab_size:
        return old_vocab_size

    LOG.info("Resizing PhoBERT embeddings %d -> %d to match tokenizer.json", old_vocab_size, tok_vocab_size)
    model.resize_token_embeddings(tok_vocab_size)
    unk_id = fast_tok.token_to_id("<unk>")
    if unk_id is None:
        unk_id = getattr(model.config, "unk_token_id", None)
    unk_idx = int(unk_id) if unk_id is not None else 3

    if torch_mod is None:
        try:
            import torch as torch_mod  # noqa: PLC0415
        except ImportError:
            torch_mod = None
    no_grad_ctx = torch_mod.no_grad() if torch_mod is not None else nullcontext()
    with no_grad_ctx:
        emb_weight = model.get_input_embeddings().weight
        emb_weight[old_vocab_size:] = emb_weight[unk_idx]
    return int(model.config.vocab_size)


def train(
    *,
    data_dir: Path,
    out_dir: Path,
    segmenter_dir: Path | None,
    model_name: str = DEFAULT_MODEL_NAME,
    epochs: int = 6,
    batch_size: int = 16,
    lr: float = 4e-5,
    weight_decay: float = 0.01,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    fp16: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from seqeval.metrics import classification_report, f1_score, precision_score, recall_score  # noqa: PLC0415
    from tokenizers import Tokenizer  # noqa: PLC0415
    from torch.utils.data import DataLoader, Dataset  # noqa: PLC0415
    from transformers import AutoConfig, AutoModelForTokenClassification, get_linear_schedule_with_warmup  # noqa: PLC0415

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    tok_json_path = out_dir / "tokenizer.json"
    convert_phobert_tokenizer(model_name, tok_json_path)
    fast_tok = Tokenizer.from_file(str(tok_json_path))
    fast_tok.no_padding()
    fast_tok.no_truncation()

    cfg = AutoConfig.from_pretrained(model_name)
    raw_pad_id = getattr(cfg, "pad_token_id", None)
    pad_id = int(raw_pad_id if raw_pad_id is not None else PHOBERT_PAD_ID)
    max_pos_tokens = int(cfg.max_position_embeddings) - pad_id - 1
    effective_max_tokens = min(max_tokens, max_pos_tokens)
    if effective_max_tokens < 2:
        raise ValueError(f"Invalid effective max_tokens={effective_max_tokens}")

    segmenter = _init_segmenter(segmenter_dir)

    train_raw = _load_jsonl(data_dir / "train.jsonl")
    dev_raw = _load_jsonl(data_dir / "dev.jsonl")
    train_examples, train_enc_stats = _encode_records(train_raw, fast_tok, segmenter, max_tokens=effective_max_tokens)
    dev_examples, dev_enc_stats = _encode_records(dev_raw, fast_tok, segmenter, max_tokens=effective_max_tokens)
    if not train_examples or not dev_examples:
        raise RuntimeError(f"Empty encoded dataset: train={len(train_examples)}, dev={len(dev_examples)}")

    class _NerDataset(Dataset):
        def __init__(self, items: list[dict[str, Any]]):
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            return self.items[idx]

    def _collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        width = max(len(x["input_ids"]) for x in batch)
        input_ids = [x["input_ids"] + [pad_id] * (width - len(x["input_ids"])) for x in batch]
        masks = [x["attention_mask"] + [0] * (width - len(x["attention_mask"])) for x in batch]
        labels = [x["labels"] + [-100] * (width - len(x["labels"])) for x in batch]
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    train_loader = DataLoader(_NerDataset(train_examples), batch_size=batch_size, shuffle=True, collate_fn=_collate)
    dev_loader = DataLoader(_NerDataset(dev_examples), batch_size=batch_size, shuffle=False, collate_fn=_collate)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    vocab_limit = resize_embeddings_if_needed(model, fast_tok, torch_mod=torch)
    for split_name, split_items in (("train", train_examples), ("dev", dev_examples)):
        for ex in split_items:
            if len(ex["input_ids"]) > effective_max_tokens:
                raise ValueError(f"{split_name} sequence exceeds max_tokens={effective_max_tokens}")
            if any(tid < 0 or tid >= vocab_limit for tid in ex["input_ids"]):
                raise ValueError(f"{split_name} token ID out of range [0, {vocab_limit})")

    model = model.to(device)

    no_decay = ("bias", "LayerNorm.weight")
    grouped = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(grouped, lr=lr)
    total_steps = max(1, len(train_loader) * epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_steps)),
        num_training_steps=total_steps,
    )
    use_amp = bool(fp16 and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_f1 = -1.0
    best_dir = out_dir / "best_model"
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            batch_dev = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(**batch_dev)
                loss = out.loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += float(loss.item())

        model.eval()
        y_true: list[list[str]] = []
        y_pred: list[list[str]] = []
        with torch.no_grad():
            for batch in dev_loader:
                batch_dev = {k: v.to(device) for k, v in batch.items() if k != "labels"}
                logits = model(**batch_dev).logits.cpu().numpy()
                preds = logits.argmax(axis=-1)
                golds = batch["labels"].numpy()
                for pred_row, gold_row in zip(preds, golds, strict=True):
                    t_seq, p_seq = [], []
                    for p_id, g_id in zip(pred_row, gold_row, strict=True):
                        if g_id == -100:
                            continue
                        t_seq.append(ID2LABEL[int(g_id)])
                        p_seq.append(ID2LABEL[int(p_id)])
                    y_true.append(t_seq)
                    y_pred.append(p_seq)

        dev_p = float(precision_score(y_true, y_pred, zero_division=0))
        dev_r = float(recall_score(y_true, y_pred, zero_division=0))
        dev_f1 = float(f1_score(y_true, y_pred, zero_division=0))
        avg_loss = total_loss / max(1, len(train_loader))
        epoch_stat = {"epoch": epoch, "train_loss": round(avg_loss, 4), "dev_precision": dev_p, "dev_recall": dev_r, "dev_f1": dev_f1}
        history.append(epoch_stat)
        LOG.info("Epoch %d/%d | loss=%.4f | P=%.4f R=%.4f F1=%.4f", epoch, epochs, avg_loss, dev_p, dev_r, dev_f1)

        if dev_f1 > best_f1:
            best_f1 = dev_f1
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(best_dir))
            (best_dir / "tokenizer.json").write_text(tok_json_path.read_text(encoding="utf-8"), encoding="utf-8")
            report_text = classification_report(y_true, y_pred, digits=4, zero_division=0)
            (best_dir / "dev_classification_report.txt").write_text(report_text, encoding="utf-8")

    metrics = {
        "model_name": model_name,
        "segmentation": "vncorenlp" if segmenter is not None else "identity",
        "device": str(device),
        "best_dev_f1": best_f1,
        "train_encoding": train_enc_stats,
        "dev_encoding": dev_enc_stats,
        "history": history,
    }
    (out_dir / "eval_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Fine-tune PhoBERT-base-v2 NER for PRODUCT & ACTIVE_INGREDIENT.")
    ap.add_argument("--data-dir", required=True, type=Path, help="Directory with train.jsonl and dev.jsonl")
    ap.add_argument("--out-dir", required=True, type=Path, help="Output directory for checkpoints & metrics")
    ap.add_argument("--segmenter-dir", type=Path, default=None, help="VnCoreNLP directory (recommended)")
    ap.add_argument("--no-vncorenlp", action="store_true", help="Disable word segmentation (identity mode)")
    ap.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    seg_dir = None if args.no_vncorenlp else args.segmenter_dir
    if not args.no_vncorenlp and seg_dir is None:
        seg_dir = args.out_dir / "segmenter"

    metrics = train(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        segmenter_dir=seg_dir,
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_tokens=args.max_tokens,
        fp16=args.fp16,
        seed=args.seed,
    )
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
