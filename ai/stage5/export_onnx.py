"""Export fine-tuned Tier-A PhoBERT checkpoint to CPU ONNX bundle and verify logit parity (T19)."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _copy_segmenter(src_dir: Path, dst_dir: Path) -> None:
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Segmenter directory not found: {src_dir}")
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    shutil.copytree(src_dir, dst_dir, symlinks=False)


def export_tier_a_onnx(
    *,
    checkpoint_dir: Path,
    bundle_dir: Path,
    segmenter_dir: Path | None = None,
    version: str = "phobert-tier-a-v0.1.0",
) -> dict[str, Any]:
    import numpy as np
    import onnxruntime as ort
    import torch
    from transformers import AutoModelForSequenceClassification
    from ai.stage5.data import load_tokenizer

    checkpoint_dir = Path(checkpoint_dir).resolve()
    bundle_dir = Path(bundle_dir).resolve()
    segmenter_dir = Path(segmenter_dir).resolve() if segmenter_dir else None

    best_model_dir = checkpoint_dir / "best_model"
    if not best_model_dir.is_dir():
        best_model_dir = checkpoint_dir
    if not best_model_dir.is_dir() or not (best_model_dir / "config.json").is_file():
        raise FileNotFoundError(
            f"Trained model checkpoint not found under {checkpoint_dir} (missing config.json)."
        )

    train_cfg_path = checkpoint_dir / "train_config.json"
    cal_report_path = checkpoint_dir / "calibration_report.json"
    train_cfg = json.loads(train_cfg_path.read_text(encoding="utf-8")) if train_cfg_path.is_file() else {}
    cal_report = json.loads(cal_report_path.read_text(encoding="utf-8")) if cal_report_path.is_file() else {}

    tokenizer = load_tokenizer(best_model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(best_model_dir), local_files_only=True).cpu().eval()

    bundle_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(bundle_dir)

    onnx_path = bundle_dir / "model.onnx"
    max_len = int(train_cfg.get("max_length") or 192)

    sample_texts = [
        "[facebookads | xuong_khop] Viên uống hỗ trợ giảm đau khớp hiệu quả.",
        "[tiki | dietary_supplements] Thực phẩm này không phải là thuốc và không có tác dụng thay thế thuốc chữa bệnh.",
        "[facebookads | lam_dep] Trị dứt điểm nám tàn nhang 100% sau 7 ngày không tái phát.",
    ]
    dummy = tokenizer(sample_texts[:2], padding=True, truncation=True, max_length=max_len, return_tensors="pt")

    torch.onnx.export(
        model,
        (dummy["input_ids"], dummy["attention_mask"]),
        str(onnx_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "logits": {0: "batch_size"},
        },
        opset_version=17,
        do_constant_folding=True,
    )

    # Verify ONNX CPU parity vs PyTorch logits and benchmark CPU latency
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    max_abs_diff = 0.0
    latencies_ms: list[float] = []
    for text in sample_texts * 4:
        pt_in = tokenizer(text, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        with torch.no_grad():
            pt_logits = model(input_ids=pt_in["input_ids"], attention_mask=pt_in["attention_mask"]).logits.numpy()

        t0 = time.perf_counter()
        ort_logits = session.run(
            ["logits"],
            {
                "input_ids": pt_in["input_ids"].numpy().astype(np.int64),
                "attention_mask": pt_in["attention_mask"].numpy().astype(np.int64),
            },
        )[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        diff = float(np.max(np.abs(pt_logits - ort_logits)))
        max_abs_diff = max(max_abs_diff, diff)

    if max_abs_diff > 1e-3:
        raise RuntimeError(f"ONNX logit parity check failed: max_abs_diff={max_abs_diff:.6f} > 1e-3")

    segmentation = str(train_cfg.get("segmentation") or "vncorenlp")
    if segmentation == "vncorenlp" and segmenter_dir is not None:
        _copy_segmenter(segmenter_dir, bundle_dir / "segmenter")

    for doc_name in ("calibration_report.json", "calibration_report.md"):
        src_doc = checkpoint_dir / doc_name
        if src_doc.is_file():
            shutil.copy2(src_doc, bundle_dir / doc_name)

    sorted_lat = sorted(latencies_ms)
    config = {
        "version": version,
        "base_model": train_cfg.get("model_name", "vinai/phobert-base-v2"),
        "seed": train_cfg.get("seed"),
        "segmentation": segmentation,
        "include_context": bool(train_cfg.get("include_context", True)),
        "max_length": max_len,
        "target_recall": float(train_cfg.get("target_recall", 0.95)),
        "threshold_tau": float(cal_report.get("threshold_tau", train_cfg.get("threshold_tau", 0.5))),
        "id2label": {"0": "COMPLIANT", "1": "FLAGGED_OR_NEI"},
        "model_onnx": "model.onnx",
        "model_onnx_sha256": _sha256_file(onnx_path),
        "parity_max_abs_diff": round(max_abs_diff, 8),
        "cpu_latency_ms": {
            "mean": round(statistics.fmean(sorted_lat), 2),
            "p50": round(sorted_lat[len(sorted_lat) // 2], 2),
            "p95": round(sorted_lat[min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))], 2),
        },
        "dev_metrics_at_tau": cal_report.get("dev_metrics_at_tau"),
        "test_metrics_at_tau": cal_report.get("test_metrics_at_tau"),
    }
    (bundle_dir / "tier_a_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export Tier-A PhoBERT checkpoint to ONNX CPU bundle and verify parity.")
    ap.add_argument("--checkpoint-dir", type=Path, default=Path("ai/checkpoints/phobert-tier-a-v0.1.0"))
    ap.add_argument("--bundle-dir", type=Path, default=Path("../models/phobert-tier-a-v0.1.0"))
    ap.add_argument("--segmenter-dir", type=Path, default=Path("../cache/vncorenlp"))
    ap.add_argument("--version", default="phobert-tier-a-v0.1.0")
    args = ap.parse_args(argv)

    cfg = export_tier_a_onnx(
        checkpoint_dir=args.checkpoint_dir,
        bundle_dir=args.bundle_dir,
        segmenter_dir=args.segmenter_dir if args.segmenter_dir and str(args.segmenter_dir).lower() != "none" else None,
        version=args.version,
    )
    print(json.dumps(cfg, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
