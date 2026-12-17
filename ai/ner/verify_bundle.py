"""End-to-end contract, CPU ONNX inference, and latency verifier for a T06 NER bundle."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from streaming.dictionary import file_payload, parse_snapshot  # noqa: E402
from streaming.ner import OnnxEngine, verified_bundle  # noqa: E402
from streaming.normalization import normalize  # noqa: E402

SMOKE_TEXTS: tuple[str, ...] = (
    "Viên uống Collagen Thủy Phân hộp 60 viên giúp đẹp da, mờ thâm nám.",
    "Bổ sung Vitamin C 1000mg và Kẽm giúp tăng sức đề kháng hiệu quả.",
    "Máy Đo Huyết Áp Cơ Microlife AG1-20 chính hãng bảo hành 24 tháng.",
    "Sụn Vi Cá Mập Orihiro kết hợp Glucosamine hỗ trợ xương khớp linh hoạt.",
)


def verify_ner_bundle(
    bundle_dir: Path,
    *,
    sample_jsonl: Path | None = None,
    dictionary_path: Path = Path("streaming/dictionaries/dictionary-v1.json"),
    limit: int = 32,
) -> dict[str, Any]:
    bundle = verified_bundle(bundle_dir)
    engine = OnnxEngine(bundle)

    # 1. Verify smoke texts and offset round-trip invariants
    smoke_outputs = engine.infer(list(SMOKE_TEXTS))
    smoke_summary = []
    for text, (status, reason, entities) in zip(SMOKE_TEXTS, smoke_outputs, strict=True):
        if status == "error":
            raise RuntimeError(f"Smoke inference failed on {text!r}: {reason}")
        for ent in entities or []:
            if text[ent["start"] : ent["end"]] != ent["text"]:
                raise AssertionError(f"Offset mismatch: {ent} vs {text!r}")
        smoke_summary.append({"text": text, "status": status, "entities": entities})

    # 2. Verify empty and over-long inputs degrade cleanly as contract specifies
    edge_results = engine.infer(["", "abc123 " * 350])
    if edge_results[0][:2] != ("skipped", "invalid_or_empty"):
        raise AssertionError(f"Unexpected empty text handling: {edge_results[0]}")
    if edge_results[1][:2] != ("error", "tokenization_or_length"):
        raise AssertionError(f"Unexpected over-long handling: {edge_results[1]}")

    # 3. Benchmark CPU inference latency (single-row and 8-row batches)
    texts_to_bench: list[str] = list(SMOKE_TEXTS) * 4
    if sample_jsonl and sample_jsonl.is_file():
        snapshot = parse_snapshot(file_payload(dictionary_path))
        loaded: list[str] = []
        with sample_jsonl.open("r", encoding="utf-8-sig") as fin:
            for line in fin:
                if len(loaded) >= limit:
                    break
                row = json.loads(line)
                raw = row.get("post_text") or ""
                norm = normalize(raw, snapshot.replacements).strip()
                if norm:
                    loaded.append(norm[:600])
        if loaded:
            texts_to_bench = loaded

    per_post_ms: list[float] = []
    sample_matches = 0
    for idx in range(0, len(texts_to_bench), 8):
        batch = texts_to_bench[idx : idx + 8]
        t0 = time.perf_counter()
        out = engine.infer(batch)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_post_ms.extend([elapsed_ms / len(batch)] * len(batch))
        for text, (status, _, entities) in zip(batch, out, strict=True):
            if status == "success" and entities:
                sample_matches += 1
                for ent in entities:
                    if text[ent["start"] : ent["end"]] != ent["text"]:
                        raise AssertionError(f"Sample offset mismatch: {ent}")

    ordered_ms = sorted(per_post_ms)
    p95_idx = min(len(ordered_ms) - 1, int(round(0.95 * (len(ordered_ms) - 1))))
    return {
        "bundle_dir": str(bundle.root),
        "version": bundle.version,
        "digest": bundle.digest,
        "segmentation": bundle.segmentation,
        "smoke_results": smoke_summary,
        "bench_posts": len(texts_to_bench),
        "bench_posts_with_entities": sample_matches,
        "latency_ms_mean": round(statistics.mean(ordered_ms), 2),
        "latency_ms_p50": round(statistics.median(ordered_ms), 2),
        "latency_ms_p95": round(ordered_ms[p95_idx], 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify packed PhoBERT-NER ONNX bundle end-to-end on CPU.")
    ap.add_argument("bundle_dir", type=Path, help="Path to packed bundle directory containing manifest.json")
    ap.add_argument("--sample-jsonl", type=Path, default=None, help="Optional FB/Tiki JSONL for real-post benchmark")
    ap.add_argument("--dictionary", type=Path, default=Path("streaming/dictionaries/dictionary-v1.json"))
    ap.add_argument("--limit", type=int, default=32)
    args = ap.parse_args(argv)

    report = verify_ner_bundle(
        args.bundle_dir,
        sample_jsonl=args.sample_jsonl,
        dictionary_path=args.dictionary,
        limit=args.limit,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
