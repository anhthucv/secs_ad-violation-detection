"""CLI runner for T26: baselines B1-B3, ablations A1/A2, RAG systems and the cascade."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.error_analysis import render_benchmark_table, render_error_analysis, write_citation_sample  # noqa: E402
from eval.metrics import align_predictions, compare_systems, summarize_system_predictions  # noqa: E402
from eval.runners import (  # noqa: E402
    BaseSystemRunner,
    CascadeRunner,
    PhraseFilterRunner,
    PostPhoBERTRunner,
    RagLLMRunner,
    SingleLLMRunner,
)
from eval.schema import POST_CLAIM_ID, load_gold_claims  # noqa: E402

LLM_BASES = ("single_llm", "single_rag", "dual_rag", "cascade")
BASES = ("phrase_filter", *LLM_BASES)
# A1: `_post` feeds the whole post as one claim (no decomposition), `_raw` skips Stage 2 normalization.
SYSTEMS = [b + s for b in BASES for s in ("", "_post", "_raw", "_post_raw")] + ["post_phobert", "post_phobert_raw"]
MAX_CONSECUTIVE_ERRORS = 10


def split_system_name(name: str) -> tuple[str, bool, bool]:
    """`cascade_post_raw` -> (`cascade`, whole post, raw text)."""
    base = name.removesuffix("_raw")
    raw = base != name
    if base == "post_phobert":
        return base, True, raw
    return base.removesuffix("_post"), base.endswith("_post"), raw


def evaluate_prediction_sets(
    *,
    gold_rows: list[dict[str, Any]],
    predictions_by_system: dict[str, list[dict[str, Any]]],
    out_dir: Path,
    post_gold_rows: list[dict[str, Any]] | None = None,
    citation_sample: int = 0,
    n_boot: int = 1000,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    gold_by_system: dict[str, list[dict[str, Any]]] = {}
    for name, preds in predictions_by_system.items():
        whole_post = bool(preds) and preds[0]["claim_id"] == POST_CLAIM_ID
        if whole_post and post_gold_rows is None:
            raise ValueError(f"{name} predicts whole posts: provide --post-gold")
        gold_by_system[name] = post_gold_rows if whole_post else gold_rows

    # The reference system goes first so the others can report token savings against it.
    baseline: float | None = None
    by_name: dict[str, dict[str, Any]] = {}
    for name in sorted(predictions_by_system, key=lambda n: n != "single_llm"):
        by_name[name] = summarize_system_predictions(
            name, gold_by_system[name], predictions_by_system[name], baseline_avg_tokens=baseline, n_boot=n_boot
        )
        if name == "single_llm":
            baseline = by_name[name].get("avg_tokens_per_claim")
    summaries = [by_name[name] for name in predictions_by_system]
    comparisons = compare_systems({
        name: align_predictions(name, gold_by_system[name], preds) for name, preds in predictions_by_system.items()
    })

    for name, preds in predictions_by_system.items():
        (out_dir / f"predictions_{name}.jsonl").write_text(
            "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in preds), encoding="utf-8"
        )
    (out_dir / "summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "comparisons.json").write_text(json.dumps(comparisons, indent=2) + "\n", encoding="utf-8")
    (out_dir / "benchmark_table.md").write_text(render_benchmark_table(summaries, comparisons), encoding="utf-8")
    (out_dir / "error_analysis.md").write_text(
        render_error_analysis(gold_by_system, predictions_by_system), encoding="utf-8"
    )
    if citation_sample:
        write_citation_sample(gold_by_system, predictions_by_system, out_dir / "citation_sample.csv", citation_sample)
    return {"systems": summaries, "comparisons": comparisons, "out_dir": str(out_dir)}


def run_system(
    runner: BaseSystemRunner, name: str, rows: list[dict[str, Any]], path: Path, *, warmup: int = 0
) -> list[dict[str, Any]]:
    """Predict `rows`, saving each result at once so a stopped run resumes; failed rows are tried again."""
    done: dict[tuple[str, str], dict[str, Any]] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                p = json.loads(line)
            except json.JSONDecodeError:
                continue  # the line being written when the run was stopped
            if not p.get("error"):
                done[(p["post_id"], p["claim_id"])] = p
    todo = [r for r in rows if (r["post_id"], r["claim_id"]) not in done]
    if not todo:
        return [done[(r["post_id"], r["claim_id"])] for r in rows]

    for row in todo[:warmup]:
        runner.predict_one(row)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in done.values()), encoding="utf-8")
    tmp.replace(path)
    failed_in_a_row = 0
    with path.open("a", encoding="utf-8") as fout:
        for i, row in enumerate(todo, start=1):
            pred = asdict(runner.predict_one(row))
            pred["system_name"] = name
            done[(row["post_id"], row["claim_id"])] = pred
            fout.write(json.dumps(pred, ensure_ascii=False) + "\n")
            fout.flush()
            failed_in_a_row = failed_in_a_row + 1 if pred["error"] else 0
            if failed_in_a_row >= MAX_CONSECUTIVE_ERRORS:
                raise SystemExit(
                    f"{name}: {failed_in_a_row} calls failed in a row, last: {pred['error']}. "
                    "Fix the service and run the same command again to resume."
                )
            if i % 50 == 0:
                print(f"{name}: {i}/{len(todo)}", file=sys.stderr)
    return [done[(r["post_id"], r["claim_id"])] for r in rows]


def add_system_args(ap: argparse.ArgumentParser) -> None:
    """Options shared by `run_benchmark` and `bench_system`."""
    ap.add_argument("--gold", type=Path, default=Path("data/gold_1000/splits_70_15_15/test.jsonl"))
    ap.add_argument("--post-gold", type=Path, default=None, help="Whole-post rows; default: post_<gold name> next to --gold.")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-post-chars", type=int, default=3000, help="Cut whole posts so LLM prompts fit VLLM_MAX_MODEL_LEN=4096.")
    ap.add_argument("--vllm-base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--vllm-model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    ap.add_argument("--vllm-api-key", default="EMPTY")
    ap.add_argument("--rag-url", default="", help="FastAPI S4 RAG endpoint (required for single_rag/dual_rag unless --in-process).")
    ap.add_argument("--guardrail-url", default="", help="FastAPI S5/S6 Cascade endpoint (optional for cascade).")
    ap.add_argument("--tier-a-bundle", type=Path, default=None, help="Path to T19 PhoBERT ONNX CPU bundle.")
    ap.add_argument("--post-tier-a-bundle", type=Path, default=None, help="B2 bundle trained on post_train.jsonl.")
    ap.add_argument("--dictionary", type=Path, default=REPO_ROOT / "streaming/dictionaries/dictionary-v1.json")
    ap.add_argument("--in-process", action="store_true", help="Run local HybridLegalRetriever + TierBAgent + Guardrail in-process (no extra HTTP servers needed beyond vLLM).")


def post_gold_path(args: argparse.Namespace) -> Path:
    return args.post_gold or args.gold.with_name(f"post_{args.gold.name}")


def load_rows(name: str, args: argparse.Namespace) -> list[dict[str, Any]]:
    """Rows a system reads: claims or whole posts, normalized as in Stage 2 unless it is a `_raw` system."""
    base, whole_post, raw = split_system_name(name)
    rows = load_gold_claims(post_gold_path(args) if whole_post else args.gold, limit=args.limit)
    if whole_post and base in LLM_BASES:
        rows = [{**r, "claim_text": r["claim_text"][: args.max_post_chars]} for r in rows]
    if raw:
        return rows
    from streaming.normalization import normalize, validate_replacements

    teencode = validate_replacements(json.loads(args.dictionary.read_text(encoding="utf-8"))["teencode"])
    return [{**r, "claim_text": normalize(r["claim_text"], teencode)} for r in rows]


def build_runner(name: str, args: argparse.Namespace) -> BaseSystemRunner:
    base = split_system_name(name)[0]
    if base == "phrase_filter":
        return PhraseFilterRunner(json.loads(args.dictionary.read_text(encoding="utf-8"))["phrases"])
    if base == "post_phobert":
        if not args.post_tier_a_bundle:
            raise ValueError("--post-tier-a-bundle is required to run post_phobert.")
        from ai.stage5.inference import TierAClassifier

        return PostPhoBERTRunner(TierAClassifier(args.post_tier_a_bundle))

    vllm = {"vllm_base_url": args.vllm_base_url, "vllm_model": args.vllm_model, "vllm_api_key": args.vllm_api_key}
    if base == "single_llm":
        return SingleLLMRunner(**vllm)
    retriever = None
    if args.in_process:
        from ai.rag.hybrid_retriever import HybridLegalRetriever

        retriever = HybridLegalRetriever()
    if base in ("single_rag", "dual_rag"):
        return RagLLMRunner(mode=base, rag_url=args.rag_url or None, local_retriever=retriever, **vllm)
    if not args.tier_a_bundle:
        raise ValueError("--tier-a-bundle is required to run cascade (from T19).")
    from ai.stage5.inference import TierAClassifier

    return CascadeRunner(
        tier_a_classifier=TierAClassifier(args.tier_a_bundle),
        guardrail_url=args.guardrail_url or None,
        rag_url=args.rag_url or None,
        in_process=args.in_process,
        local_retriever=retriever,
        **vllm,
    )


def _command_output(*cmd: str) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10, cwd=REPO_ROOT, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def system_config(name: str, args: argparse.Namespace) -> dict[str, Any]:
    """Everything that can change this system's predictions. Never includes the API key."""
    base, whole_post, _ = split_system_name(name)
    gold = post_gold_path(args) if whole_post else args.gold
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    cfg: dict[str, Any] = {
        "git_commit": _command_output("git", "rev-parse", "HEAD"),
        "gold": str(gold),
        "gold_sha256": sha(gold),
        "limit": args.limit,
        "dictionary_sha256": sha(args.dictionary),
    }
    if whole_post and base in LLM_BASES:
        cfg["max_post_chars"] = args.max_post_chars
    bundle = {"cascade": args.tier_a_bundle, "post_phobert": args.post_tier_a_bundle}.get(base)
    if bundle:
        bundle_cfg = json.loads((bundle / "tier_a_config.json").read_text(encoding="utf-8"))
        cfg["bundle"] = {"path": str(bundle), **{k: bundle_cfg.get(k) for k in ("model_onnx_sha256", "threshold_tau")}}
    if base in LLM_BASES:
        cfg["vllm_model"] = args.vllm_model
    if base in LLM_BASES and base != "single_llm":
        cfg.update(rag_url=args.rag_url, guardrail_url=args.guardrail_url, in_process=args.in_process)
    return cfg


def hardware_info() -> dict[str, Any]:
    return {
        "machine": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "gpu": _command_output("nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"),
    }


def record_run(meta_path: Path, name: str, config: dict[str, Any]) -> None:
    """Add this system to `run_meta.json`; refuse to resume results made with another setup."""
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {"systems": {}}
    old = meta["systems"].get(name)
    if old and old["config"] != config:
        changed = sorted(k for k in old["config"].keys() | config.keys() if old["config"].get(k) != config.get(k))
        raise SystemExit(f"{meta_path.parent} holds {name} results made with different {changed}. Use another --out-dir.")
    if not old:
        meta["systems"][name] = {
            "config": config,
            "uncommitted_changes": bool(_command_output("git", "status", "--porcelain", "--", "ai", "eval", "streaming")),
            "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **hardware_info(),
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run T26 evaluation harness or score saved prediction JSONLs.")
    add_system_args(ap)
    ap.add_argument("--out-dir", type=Path, default=Path("eval/outputs"))
    ap.add_argument("--systems", nargs="+", choices=SYSTEMS, default=["single_llm"], metavar="SYSTEM", help=", ".join(SYSTEMS))
    ap.add_argument("--merge-predictions", nargs="*", default=[], help="Score saved JSONLs as name=path pairs.")
    ap.add_argument("--warmup", type=int, default=3, help="Unrecorded calls before timing starts.")
    ap.add_argument("--citation-sample", type=int, default=0, help="Export N claim/citation pairs for manual checking.")
    args = ap.parse_args(argv)

    gold_rows = load_gold_claims(args.gold, limit=args.limit)
    predictions_by_system: dict[str, list[dict[str, Any]]] = {}

    if args.merge_predictions:
        for spec in args.merge_predictions:
            if "=" not in spec:
                raise ValueError(f"Expected name=path for --merge-predictions, got {spec!r}")
            name, path_str = spec.split("=", 1)
            predictions_by_system[name.strip()] = [
                json.loads(line)
                for line in Path(path_str).read_text(encoding="utf-8-sig").splitlines()
                if line.strip()
            ]
    else:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for name in args.systems:
            rows = load_rows(name, args)
            runner = build_runner(name, args)
            record_run(args.out_dir / "run_meta.json", name, system_config(name, args))
            predictions_by_system[name] = run_system(
                runner, name, rows, args.out_dir / f"predictions_{name}.jsonl", warmup=args.warmup
            )

    post_gold = post_gold_path(args)
    evaluate_prediction_sets(
        gold_rows=gold_rows,
        post_gold_rows=load_gold_claims(post_gold, limit=args.limit) if post_gold.is_file() else None,
        predictions_by_system=predictions_by_system,
        out_dir=args.out_dir,
        citation_sample=args.citation_sample,
    )
    print((args.out_dir / "benchmark_table.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
