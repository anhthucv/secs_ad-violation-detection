"""CLI runner for Stage 3 (OCR/ASR enrichment + Atomic Claim Decomposition T14)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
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


def errors_path(out_jsonl: Path) -> Path:
    return out_jsonl.with_name(f"{out_jsonl.stem}.errors.jsonl")


def _check_post_ids(posts: list[dict[str, Any]]) -> None:
    """Resume matches posts by `post_id`, so each one must be present and unique."""
    ids = [str(p.get("post_id") or "") for p in posts]
    missing = ids.count("")
    duplicated = sum(1 for pid, n in Counter(ids).items() if pid and n > 1)
    if missing or duplicated:
        raise ValueError(f"Input needs unique post_id values: {missing} posts without one, {duplicated} repeated ids")


def _read_done_ids(out_jsonl: Path) -> set[str]:
    """Return finished `post_id`s and repair a last line left without its newline by an interrupted run."""
    if not out_jsonl.is_file():
        return set()
    data = out_jsonl.read_bytes()
    *lines, tail = data.split(b"\n")
    done: set[str] = set()
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            done.add(str(json.loads(line)["post_id"]))
        except (ValueError, KeyError, TypeError):
            raise ValueError(f"{out_jsonl}: line {number} is not a valid result. Fix the file before using --resume") from None
    if tail:
        try:
            done.add(str(json.loads(tail)["post_id"]))
        except (ValueError, KeyError, TypeError):
            with out_jsonl.open("r+b") as fout:
                fout.truncate(len(data) - len(tail))
        else:
            with out_jsonl.open("ab") as fout:
                fout.write(b"\n")
    return done


def run_pipeline(
    *,
    input_jsonl: Path,
    out_jsonl: Path,
    mode: str = "local",
    limit: int | None = None,
    options: dict[str, Any] | None = None,
    resume: bool = False,
    max_consecutive_errors: int = 5,
) -> dict[str, Any]:
    """Append each result to `out_jsonl` as soon as it is ready and log failures to `<out>.errors.jsonl`."""
    if mode != "local":
        raise ValueError(f"Unsupported mode: {mode!r}. Only 'local' is supported.")
    if max_consecutive_errors < 1:
        raise ValueError("max_consecutive_errors must be at least 1")
    if not input_jsonl.is_file():
        raise FileNotFoundError(f"Input JSONL not found: {input_jsonl}")
    posts = _load_posts(input_jsonl, limit)
    _check_post_ids(posts)
    if not resume and out_jsonl.exists() and out_jsonl.stat().st_size > 0:
        raise FileExistsError(f"{out_jsonl} already has data. Use --resume to continue it, or another --out-jsonl")
    done = _read_done_ids(out_jsonl) if resume else set()
    todo = [p for p in posts if str(p["post_id"]) not in done]
    opts = dict(options or {})

    counts: dict[str, Counter[Any]] = {k: Counter() for k in ("backend", "claim_status", "asr_status", "ocr_status")}
    stage_errors: Counter[str] = Counter()
    succeeded = with_claims = total_claims = streak = 0
    stopped_early = False

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with (
        out_jsonl.open("a", encoding="utf-8", newline="\n") as fout,
        errors_path(out_jsonl).open("a", encoding="utf-8", newline="\n") as ferr,
    ):
        def log_error(post_id: Any, stage: str, error_type: str) -> None:
            # Only the error type: messages may quote the post.
            stage_errors[stage] += 1
            failed_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            record = {"post_id": post_id, "stage": stage, "error_type": error_type, "failed_at": failed_at}
            ferr.write(json.dumps(record, ensure_ascii=False) + "\n")
            ferr.flush()

        for post in todo:
            try:
                rec = process_post_sync(post, **opts)
            except Exception as exc:  # one bad post must not stop the batch
                log_error(post["post_id"], "claims", type(exc).__name__)
                streak += 1
                if streak >= max_consecutive_errors:
                    stopped_early = True
                    break
                continue
            streak = 0
            for stage in ("ocr", "asr"):
                if rec.get(f"{stage}_status") == "error":
                    log_error(post["post_id"], stage, str(rec.get(f"{stage}_error") or "unknown").split(":", 1)[0])
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

            succeeded += 1
            with_claims += rec.get("claim_count", 0) > 0
            total_claims += int(rec.get("claim_count", 0))
            for field, counter in counts.items():
                counter[rec.get(field)] += 1

    failed = stage_errors["claims"]
    skipped = len(posts) - len(todo)
    return {
        "mode": mode,
        "posts_total": len(posts),
        "posts_processed": succeeded,
        "posts_failed": failed,
        "posts_skipped": skipped,
        "posts_not_run": len(todo) - succeeded - failed,
        "stopped_early": stopped_early,
        "ocr_errors": stage_errors["ocr"],
        "asr_errors": stage_errors["asr"],
        "claim_errors": failed,
        "posts_with_claims": with_claims,
        "total_claims": total_claims,
        **{f"by_{field}": dict(counter) for field, counter in counts.items()},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Stage 3 OCR/ASR + T14 Claim Decomposition.")
    ap.add_argument("--input", type=Path, help="Input posts JSONL.")
    ap.add_argument("--out-jsonl", type=Path, default=Path("ai/outputs/stage3_claims.jsonl"))
    ap.add_argument("--mode", choices=["local"], default="local")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", action="store_true", help="Continue --out-jsonl: skip posts it already has.")
    ap.add_argument("--max-consecutive-errors", type=int, default=5, help="Stop after N failed posts in a row (vLLM may be down).")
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

    try:
        summary = run_pipeline(
            input_jsonl=args.input,
            out_jsonl=args.out_jsonl,
            mode=args.mode,
            limit=args.limit,
            options=options,
            resume=args.resume,
            max_consecutive_errors=args.max_consecutive_errors,
        )
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        ap.exit(2, f"error: {exc}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["stopped_early"]:
        print(
            f"Stopped after {args.max_consecutive_errors} failed posts in a row. Check vLLM, then rerun with --resume.",
            file=sys.stderr,
        )
    return 1 if summary["claim_errors"] or summary["stopped_early"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
