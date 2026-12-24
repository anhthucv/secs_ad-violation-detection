"""Markdown comparison table and Error Analysis generator for T26."""

from __future__ import annotations

from typing import Any, Sequence

from eval.metrics import check_citation_faithfulness


def render_benchmark_table(summaries: Sequence[dict[str, Any]]) -> str:
    """Render side-by-side comparison Markdown table for Single LLM / Single RAG / Dual-RAG / Cascade."""
    lines = [
        "# T26 Benchmark Comparison Report",
        "",
        "| System | Claims | Binary Recall | Binary F1 | 6-Class Macro-F1 | Faithfulness | Avg Latency (ms) | Total GPU Tokens | GPU Token Savings | Tier-B Escalation |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        faith = f"{s['citation_faithfulness']*100:.2f}%" if s.get("citation_faithfulness") is not None else "N/A"
        sav = f"{s['gpu_token_savings_vs_single_llm_pct']:.2f}%" if s.get("gpu_token_savings_vs_single_llm_pct") is not None else "—"
        lines.append(
            f"| `{s['system']}` | {s['total_claims']} | {s['binary_recall']:.4f} | {s['binary_f1']:.4f} | "
            f"{s['macro_f1_6class']:.4f} | {faith} | {s['latency_ms_mean']:.1f} | {s['total_tokens']} | "
            f"{sav} | {s['tier_b_escalation_rate']*100:.1f}% |"
        )
    lines.append("")
    return "\n".join(lines)


def render_error_analysis(
    gold_rows: Sequence[dict[str, Any]],
    predictions_by_system: dict[str, Sequence[dict[str, Any]]],
    *,
    max_examples: int = 15,
) -> str:
    """Generate structured error analysis (FN, FP, ungrounded citations) per evaluated system."""
    gold_map = {(str(g["post_id"]), str(g["claim_id"])): g for g in gold_rows}
    lines = ["# T26 Error Analysis", ""]

    for sys_name, preds in predictions_by_system.items():
        fn_cases: list[dict[str, Any]] = []
        fp_cases: list[dict[str, Any]] = []
        cit_errors: list[dict[str, Any]] = []

        for p in preds:
            key = (str(p["post_id"]), str(p["claim_id"]))
            g = gold_map.get(key)
            if not g:
                continue
            g_bin = int(g["gold_binary"])
            p_bin = int(p.get("pred_binary") or 0)
            if g_bin == 1 and p_bin == 0:
                fn_cases.append({"key": key, "gold": g, "pred": p})
            elif g_bin == 0 and p_bin == 1:
                fp_cases.append({"key": key, "gold": g, "pred": p})

            faith = check_citation_faithfulness(p)
            if faith["ungrounded"]:
                cit_errors.append({"key": key, "gold": g, "pred": p, "ungrounded": faith["ungrounded"]})

        lines.extend([
            f"## System: `{sys_name}`",
            f"- False Negatives (missed violations/NEI): **{len(fn_cases)}**",
            f"- False Positives (compliant flagged): **{len(fp_cases)}**",
            f"- Claims with ungrounded citations: **{len(cit_errors)}**",
            "",
        ])

        if fn_cases:
            lines.append("### Top False Negatives")
            for item in fn_cases[:max_examples]:
                g, p = item["gold"], item["pred"]
                lines.append(
                    f"- `{g['post_id']} {g['claim_id']}` (gold=`{g['gold_label']}`, pred=`{p.get('pred_label')}`): "
                    f"{g['claim_text'][:140]} — *reason:* {p.get('reason') or p.get('error') or ''}"
                )
            lines.append("")

        if fp_cases:
            lines.append("### Top False Positives")
            for item in fp_cases[:max_examples]:
                g, p = item["gold"], item["pred"]
                lines.append(
                    f"- `{g['post_id']} {g['claim_id']}` (gold=`{g['gold_label']}`, pred=`{p.get('pred_label')}`): "
                    f"{g['claim_text'][:140]} — *reason:* {p.get('reason') or ''}"
                )
            lines.append("")

        if cit_errors:
            lines.append("### Ungrounded Citation Samples")
            for item in cit_errors[:max_examples]:
                g = item["gold"]
                lines.append(f"- `{g['post_id']} {g['claim_id']}`: `{item['ungrounded']}`")
            lines.append("")

    return "\n".join(lines)
