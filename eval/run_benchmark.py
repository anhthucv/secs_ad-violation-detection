"""CLI runner for T26 evaluation (`Single LLM vs Single RAG vs Dual-RAG vs Cascade`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.error_analysis import render_benchmark_table, render_error_analysis  # noqa: E402
from eval.metrics import summarize_system_predictions  # noqa: E402
from eval.runners import CascadeRunner, RagLLMRunner, SingleLLMRunner  # noqa: E402
from eval.schema import load_gold_claims  # noqa: E402


def evaluate_prediction_sets(
    *,
    gold_rows: list[dict[str, Any]],
    predictions_by_system: dict[str, list[dict[str, Any]]],
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    baseline_tokens: int | None = None
    if "single_llm" in predictions_by_system:
        baseline_tokens = sum(int(p.get("total_tokens") or 0) for p in predictions_by_system["single_llm"])

    summaries: list[dict[str, Any]] = []
    for sys_name, preds in predictions_by_system.items():
        (out_dir / f"predictions_{sys_name}.jsonl").write_text(
            "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in preds),
            encoding="utf-8",
        )
        summaries.append(
            summarize_system_predictions(sys_name, gold_rows, preds, baseline_total_tokens=baseline_tokens)
        )

    (out_dir / "summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "benchmark_table.md").write_text(render_benchmark_table(summaries), encoding="utf-8")
    (out_dir / "error_analysis.md").write_text(render_error_analysis(gold_rows, predictions_by_system), encoding="utf-8")
    return {"systems": summaries, "out_dir": str(out_dir)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run T26 evaluation harness or score saved prediction JSONLs.")
    ap.add_argument("--gold", type=Path, default=Path("data/pilot_100/splits_70_15_15/test.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("eval/outputs"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--systems",
        nargs="+",
        choices=["single_llm", "single_rag", "dual_rag", "cascade"],
        default=["single_llm"],
    )
    ap.add_argument("--merge-predictions", nargs="*", default=[], help="Score saved JSONLs as name=path pairs.")
    ap.add_argument("--vllm-base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--vllm-model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    ap.add_argument("--vllm-api-key", default="EMPTY")
    ap.add_argument("--rag-url", default="", help="FastAPI S4 RAG endpoint (required for single_rag/dual_rag unless --in-process).")
    ap.add_argument("--guardrail-url", default="", help="FastAPI S5/S6 Cascade endpoint (optional for cascade).")
    ap.add_argument("--tier-a-bundle", type=Path, default=None, help="Path to T19 PhoBERT ONNX CPU bundle.")
    ap.add_argument("--in-process", action="store_true", help="Run local HybridLegalRetriever + TierBAgent + Guardrail in-process (no extra HTTP servers needed beyond vLLM).")
    args = ap.parse_args(argv)

    gold_rows = load_gold_claims(args.gold, limit=args.limit)
    predictions_by_system: dict[str, list[dict[str, Any]]] = {}

    if args.merge_predictions:
        for spec in args.merge_predictions:
            if "=" not in spec:
                raise ValueError(f"Expected name=path for --merge-predictions, got {spec!r}")
            name, path_str = spec.split("=", 1)
            preds = [
                json.loads(line)
                for line in Path(path_str).read_text(encoding="utf-8-sig").splitlines()
                if line.strip()
            ]
            predictions_by_system[name.strip()] = preds
    else:
        local_retriever = None
        if args.in_process:
            from ai.rag.hybrid_retriever import HybridLegalRetriever

            local_retriever = HybridLegalRetriever()

        for sys_name in args.systems:
            if sys_name == "single_llm":
                runner = SingleLLMRunner(
                    vllm_base_url=args.vllm_base_url,
                    vllm_model=args.vllm_model,
                    vllm_api_key=args.vllm_api_key,
                )
            elif sys_name in ("single_rag", "dual_rag"):
                if not args.rag_url and local_retriever is None:
                    raise ValueError(f"Provide --rag-url or --in-process to run {sys_name}.")
                runner = RagLLMRunner(
                    mode=sys_name,
                    rag_url=args.rag_url or None,
                    local_retriever=local_retriever,
                    vllm_base_url=args.vllm_base_url,
                    vllm_model=args.vllm_model,
                    vllm_api_key=args.vllm_api_key,
                )
            elif sys_name == "cascade":
                if not args.tier_a_bundle:
                    raise ValueError("--tier-a-bundle is required to run cascade (from T19).")
                from ai.stage5.inference import TierAClassifier

                tier_a = TierAClassifier(args.tier_a_bundle)
                runner = CascadeRunner(
                    tier_a_classifier=tier_a,
                    guardrail_url=args.guardrail_url or None,
                    rag_url=args.rag_url or None,
                    in_process=args.in_process,
                    local_retriever=local_retriever,
                    vllm_base_url=args.vllm_base_url,
                    vllm_model=args.vllm_model,
                    vllm_api_key=args.vllm_api_key,
                )
            else:
                raise ValueError(f"Unsupported system: {sys_name}")
            predictions_by_system[sys_name] = runner.predict_all(gold_rows)

    res = evaluate_prediction_sets(gold_rows=gold_rows, predictions_by_system=predictions_by_system, out_dir=args.out_dir)
    print(json.dumps(res["systems"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
