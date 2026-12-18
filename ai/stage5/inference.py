"""CPU ONNX Runtime inference wrapper for Stage 5 Tier-A claim filtering (T19)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.stage5.calibration import compute_binary_metrics  # noqa: E402
from ai.stage5.data import TextSegmenter, format_claim_input, load_claim_split  # noqa: E402


def _softmax_prob_positive(logits_row: Sequence[float]) -> float:
    m = max(logits_row[0], logits_row[1])
    e0 = math.exp(logits_row[0] - m)
    e1 = math.exp(logits_row[1] - m)
    return e1 / (e0 + e1)


class TierAClassifier:
    """Runs CPU ONNX PhoBERT-base sequence classification and routes using calibrated `tau`."""

    def __init__(
        self,
        bundle_dir: Path,
        *,
        threshold_tau: float | None = None,
        segmenter_dir: Path | None = None,
        verify_sha256: bool = True,
        num_threads: int = 4,
    ) -> None:
        import onnxruntime as ort
        from transformers import AutoTokenizer

        self.bundle_dir = Path(bundle_dir).resolve()
        cfg_path = self.bundle_dir / "tier_a_config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing tier_a_config.json in {self.bundle_dir}")
        self.config = json.loads(cfg_path.read_text(encoding="utf-8"))

        onnx_path = self.bundle_dir / str(self.config.get("model_onnx") or "model.onnx")
        if not onnx_path.is_file():
            raise FileNotFoundError(f"Missing ONNX model: {onnx_path}")

        expected_sha = self.config.get("model_onnx_sha256")
        if verify_sha256 and expected_sha:
            h = hashlib.sha256()
            with onnx_path.open("rb") as f:
                while chunk := f.read(65536):
                    h.update(chunk)
            if h.hexdigest() != expected_sha:
                raise ValueError(f"SHA-256 mismatch for {onnx_path}")

        self.threshold_tau = float(threshold_tau if threshold_tau is not None else self.config["threshold_tau"])
        self.include_context = bool(self.config.get("include_context", True))
        self.max_length = int(self.config.get("max_length", 192))

        seg_mode = str(self.config.get("segmentation") or "identity")
        resolved_seg_dir = segmenter_dir or (self.bundle_dir / "segmenter" if (self.bundle_dir / "segmenter").is_dir() else None)
        self.segmenter = TextSegmenter(mode=seg_mode, segmenter_dir=resolved_seg_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.bundle_dir), use_fast=False, local_files_only=True)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    def predict_batch(self, rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        import numpy as np

        if not rows:
            return []
        formatted = [
            self.segmenter.segment(format_claim_input(row, include_context=self.include_context))
            for row in rows
        ]
        encoded = self.tokenizer(
            formatted,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="np",
        )
        t0 = time.perf_counter()
        logits = self.session.run(
            ["logits"],
            {
                "input_ids": encoded["input_ids"].astype(np.int64),
                "attention_mask": encoded["attention_mask"].astype(np.int64),
            },
        )[0]
        per_item_ms = (time.perf_counter() - t0) * 1000.0 / len(rows)

        results: list[dict[str, Any]] = []
        for row, logit_pair in zip(rows, logits):
            p_flag = _softmax_prob_positive([float(logit_pair[0]), float(logit_pair[1])])
            escalate = p_flag >= self.threshold_tau
            results.append({
                "post_id": row.get("post_id"),
                "claim_id": row.get("claim_id"),
                "claim_text": row.get("claim_text"),
                "p_flag": round(p_flag, 6),
                "threshold_tau": self.threshold_tau,
                "pred_label_id": 1 if escalate else 0,
                "decision": "ESCALATE_TIER_B" if escalate else "COMPLIANT",
                "latency_ms": round(per_item_ms, 2),
            })
        return results

    def predict_text(self, claim_text: str, *, platform: str = "", product_category: str = "") -> dict[str, Any]:
        return self.predict_batch([
            {"claim_text": claim_text, "platform": platform, "product_category": product_category}
        ])[0]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run CPU ONNX Tier-A inference (T19).")
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--text", default="")
    ap.add_argument("--platform", default="")
    ap.add_argument("--category", default="")
    ap.add_argument("--input-jsonl", type=Path, default=None)
    ap.add_argument("--out-jsonl", type=Path, default=None)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args(argv)

    clf = TierAClassifier(args.bundle, threshold_tau=args.tau)
    if args.text:
        print(json.dumps(clf.predict_text(args.text, platform=args.platform, product_category=args.category), ensure_ascii=False, indent=2))
        return 0

    if not args.input_jsonl:
        ap.error("Provide either --text or --input-jsonl")

    rows = load_claim_split(args.input_jsonl, include_context=clf.include_context)
    preds: list[dict[str, Any]] = []
    for start in range(0, len(rows), args.batch_size):
        preds.extend(clf.predict_batch(rows[start : start + args.batch_size]))

    if args.out_jsonl:
        args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.out_jsonl.open("w", encoding="utf-8") as fout:
            for r in preds:
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary: dict[str, Any] = {
        "total": len(preds),
        "escalated_to_tier_b": sum(1 for p in preds if p["decision"] == "ESCALATE_TIER_B"),
        "resolved_at_tier_a": sum(1 for p in preds if p["decision"] == "COMPLIANT"),
    }
    if all("label_id" in r for r in rows):
        metrics = compute_binary_metrics(
            [int(r["label_id"]) for r in rows],
            [float(p["p_flag"]) for p in preds],
            clf.threshold_tau,
        )
        summary["metrics"] = metrics
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
