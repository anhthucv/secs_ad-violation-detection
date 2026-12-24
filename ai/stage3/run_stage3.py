"""CLI runner for Stage 3 (OCR/ASR enrichment + Atomic Claim Decomposition T14) via local execution or Celery."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.stage3.claim_decomposer import check_vllm_health  # noqa: E402
from ai.stage3.tasks import process_post_sync  # noqa: E402


def _load_posts(path: Path, limit: int | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as fin:
        for line in fin:
            stripped = line.strip()
            if not stripped:
                continue
            rows.append(json.loads(stripped))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def run_pipeline(
    *,
    input_jsonl: Path,
    out_jsonl: Path,
    mode: str = "local",
    limit: int | None = None,
    options: dict[str, Any] | None = None,
    celery_timeout: float = 300.0,
) -> dict[str, Any]:
    if not input_jsonl.is_file():
        raise FileNotFoundError(f"Input JSONL not found: {input_jsonl}")
    posts = _load_posts(input_jsonl, limit)
    opts = dict(options or {})

    results: list[dict[str, Any]] = []
    if mode == "local":
        for post in posts:
            results.append(process_post_sync(post, **opts))
    elif mode == "celery":
        from ai.stage3.tasks import process_post_task

        async_results = [process_post_task.delay(post, opts) for post in posts]
        for ar in async_results:
            results.append(ar.get(timeout=celery_timeout))
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fout:
        for rec in results:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    backend_counts = Counter(r.get("backend") for r in results)
    claim_status_counts = Counter(r.get("claim_status") for r in results)
    asr_status_counts = Counter(r.get("asr_status") for r in results)
    ocr_status_counts = Counter(r.get("ocr_status") for r in results)

    return {
        "mode": mode,
        "posts_processed": len(results),
        "posts_with_claims": sum(1 for r in results if r.get("claim_count", 0) > 0),
        "total_claims": sum(int(r.get("claim_count", 0)) for r in results),
        "by_backend": dict(backend_counts),
        "by_claim_status": dict(claim_status_counts),
        "by_asr_status": dict(asr_status_counts),
        "by_ocr_status": dict(ocr_status_counts),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Stage 3 OCR/ASR + T14 Claim Decomposition locally or via Celery.")
    ap.add_argument("--input", type=Path, help="Input posts JSONL.")
    ap.add_argument("--out-jsonl", type=Path, default=Path("ai/outputs/stage3_claims.jsonl"))
    ap.add_argument("--mode", choices=["local", "celery"], default="local")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--backend", choices=["vllm", "rule"], default="vllm")
    ap.add_argument("--fallback-rule", action="store_true", help="Fallback to rule backend if vLLM fails.")
    ap.add_argument("--max-claims", type=int, default=8)
    ap.add_argument("--dictionary", type=Path, default=Path("streaming/dictionaries/dictionary-v1.json"))
    ap.add_argument("--vllm-base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--vllm-model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    ap.add_argument("--vllm-api-key", default="EMPTY")
    ap.add_argument("--vllm-timeout", type=float, default=60.0)
    ap.add_argument("--whisper-model-dir", default="")
    ap.add_argument("--whisper-device", default="cuda")
    ap.add_argument("--whisper-compute-type", default="float16")
    ap.add_argument("--media-base-dir", default="")
    ap.add_argument("--enable-live-ocr", action="store_true")
    ap.add_argument("--ocr-gpu", action="store_true")
    ap.add_argument("--celery-timeout", type=float, default=300.0)
    ap.add_argument("--check-vllm", action="store_true", help="Check vLLM /models endpoint health and exit.")
    args = ap.parse_args(argv)

    if args.check_vllm:
        print(json.dumps(check_vllm_health(args.vllm_base_url, args.vllm_api_key), ensure_ascii=False, indent=2))
        return 0

    if not args.input:
        ap.error("--input is required unless --check-vllm is set")

    options: dict[str, Any] = {
        "dictionary_path": str(args.dictionary),
        "backend": args.backend,
        "fallback_rule": args.fallback_rule,
        "max_claims": args.max_claims,
        "vllm_base_url": args.vllm_base_url,
        "vllm_model": args.vllm_model,
        "vllm_api_key": args.vllm_api_key,
        "vllm_timeout": args.vllm_timeout,
        "enable_live_ocr": args.enable_live_ocr,
        "ocr_gpu": args.ocr_gpu,
    }
    if args.whisper_model_dir:
        options["whisper_model_dir"] = args.whisper_model_dir
        options["whisper_device"] = args.whisper_device
        options["whisper_compute_type"] = args.whisper_compute_type
    if args.media_base_dir:
        options["media_base_dir"] = args.media_base_dir

    summary = run_pipeline(
        input_jsonl=args.input,
        out_jsonl=args.out_jsonl,
        mode=args.mode,
        limit=args.limit,
        options=options,
        celery_timeout=args.celery_timeout,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
