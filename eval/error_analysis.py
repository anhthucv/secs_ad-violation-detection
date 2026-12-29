"""Markdown comparison tables, error analysis and the citation sample for T26."""

from __future__ import annotations

import csv
import random
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from eval.metrics import check_citation_faithfulness
from eval.schema import is_violation

GROUP_FIELDS = ("gold_label", "claim_source", "platform")


def _num(value: Any, digits: int = 4) -> str:
    return "N/A" if value is None else f"{value:.{digits}f}"


def _pct(value: Any) -> str:
    return "N/A" if value is None else f"{value * 100:.1f}%"


def _with_ci(value: Any, ci: Sequence[float] | None) -> str:
    return _num(value) if value is None or not ci else f"{value:.3f} [{ci[0]:.3f}; {ci[1]:.3f}]"


def _table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    if not rows:
        return []
    return [
        "| " + " | ".join(header) + " |",
        "|---" * len(header) + "|",
        *("| " + " | ".join(str(c) for c in r) + " |" for r in rows),
        "",
    ]


def render_benchmark_table(summaries: Sequence[dict[str, Any]], comparisons: Sequence[dict[str, Any]] = ()) -> str:
    lines = ["# T26 Benchmark Comparison Report", ""]
    for s in summaries:
        if s["errors"]:
            lines += [f"> **{s['system']}: {s['errors']}/{s['total_claims']} calls failed** and are left out of every metric below.", ""]
    done = [s for s in summaries if s["errors"] < s["total_claims"]]

    quality = []
    for s in done:
        if s["unit"] == "post":
            continue
        ci, v = s["ci95"], s["violation"]
        quality.append([
            f"`{s['system']}`", s["total_claims"] - s["errors"],
            _with_ci(v["recall"], ci["violation_recall"]), _num(v["precision"]),
            _with_ci(v["f1"], ci["violation_f1"]), _with_ci(s.get("macro_f1_6class"), ci.get("macro_f1_6class")),
            _num(s.get("nei", {}).get("f1")), _num(s["binary_recall"]),
        ])
    lines += ["## Claim level [95% CI]", ""] + _table(
        ["System", "Scored", "Violation Recall", "Violation Precision", "Violation F1", "6-class Macro-F1", "NEI F1", "Flagged+NEI Recall"], quality
    )

    posts, no_media = [], []
    for s in done:
        m, ci = s.get("post_level"), s.get("ci95", {})
        if not m:
            continue
        posts.append([f"`{s['system']}`", m["total"], _with_ci(m["recall"], ci.get("post_recall")), _num(m["precision"]), _with_ci(m["f1"], ci.get("post_f1"))])
        if "without_ocr_asr" in s:
            a2 = s["without_ocr_asr"]
            no_media.append([
                f"`{s['system']}`", _num(m["recall"]), _num(a2["post_level"]["recall"]), _num(m["f1"]), _num(a2["post_level"]["f1"]),
                s["pred_label_distribution"].get("NEI", 0), a2["nei_predicted"],
            ])
    lines += ["## Post level [95% CI]", ""] + _table(["System", "Posts", "Recall", "Precision", "F1"], posts)
    lines += ["## A2: dropping OCR/ASR claims (post level)", ""] + _table(
        ["System", "Recall, all", "Recall, post text", "F1, all", "F1, post text", "NEI, all", "NEI, post text"], no_media
    )

    lines += ["## Tier A", ""] + _table(
        ["System", "ROC-AUC", "PR-AUC", "ECE", "Cleared", "Missed violations", "Missed NEI"],
        [[f"`{s['system']}`", _num(t["roc_auc"]), _num(t["pr_auc"]), _num(t["ece"]), _pct(t["cleared_rate"]), t["missed_violations"], t["missed_nei"]]
         for s in done if (t := s.get("tier_a"))],
    )
    lines += ["## Citations", ""] + _table(
        ["System", "Citations", "Faithful, as the model wrote them", "Faithful, after guardrail", "Changed to NEI by guardrail"],
        [[f"`{s['system']}`", s["citation_totals"]["total_citations"], _pct(s["citation_faithfulness"]),
          _pct(s.get("guardrail", {}).get("citations_after", {}).get("faithfulness")), _pct(s.get("guardrail", {}).get("changed_to_nei_rate"))]
         for s in done if s["citation_totals"]["total_citations"] or "guardrail" in s],
    )
    lines += ["## Latency and tokens (one request at a time)", ""] + _table(
        ["System", "p50 ms", "p95 ms", "p99 ms", "Stage p50 ms", "Tokens/item", "Tokens saved vs single_llm", "To Tier B"],
        [[f"`{s['system']}`", s["latency_ms_p50"], s["latency_ms_p95"], s["latency_ms_p99"],
          ", ".join(f"{k} {v['p50']}" for k, v in s["stage_latency_ms"].items()) or "N/A", s["avg_tokens_per_claim"],
          "N/A" if s["gpu_token_savings_vs_single_llm_pct"] is None else f"{s['gpu_token_savings_vs_single_llm_pct']}%",
          _pct(s["tier_b_escalation_rate"])]
         for s in done],
    )
    if comparisons:
        lines += ["## McNemar tests on violation verdicts", ""] + _table(
            ["Level", "A", "B", "Items", "Only A right", "Only B right", "p"],
            [[c["level"], f"`{c['a']}`", f"`{c['b']}`", c["n"], c["only_a_right"], c["only_b_right"], f"{c['p_value']:.4f}"] for c in comparisons],
        )
    return "\n".join(lines)


def _error_groups(cases: Sequence[dict[str, Any]], candidates: Sequence[dict[str, Any]]) -> list[str]:
    rows = []
    for field in GROUP_FIELDS:
        totals = Counter(str(g.get(field) or "") for g in candidates)
        for value, n in Counter(str(c["gold"].get(field) or "") for c in cases).most_common():
            rows.append([field, f"`{value}`", n, totals[value], f"{n / totals[value] * 100:.1f}%"])
    return _table(["Group", "Value", "Errors", "Items", "Error rate"], rows)


def render_error_analysis(
    gold_by_system: dict[str, Sequence[dict[str, Any]]],
    predictions_by_system: dict[str, Sequence[dict[str, Any]]],
    *,
    max_examples: int = 15,
) -> str:
    """Missed and false violations per system, grouped by label, claim source and platform."""
    lines = ["# T26 Error Analysis", ""]
    for name, preds in predictions_by_system.items():
        gold = {(str(g["post_id"]), str(g["claim_id"])): g for g in gold_by_system[name]}
        items = [{"gold": gold[k], "pred": p} for p in preds if (k := (str(p["post_id"]), str(p["claim_id"]))) in gold]
        failed = [i for i in items if i["pred"].get("error")]
        items = [i for i in items if not i["pred"].get("error")]
        missed = [i for i in items if is_violation(i["gold"]["gold_label"]) and not is_violation(i["pred"]["pred_label"])]
        false = [i for i in items if not is_violation(i["gold"]["gold_label"]) and is_violation(i["pred"]["pred_label"])]
        ungrounded = []
        for i in items:
            p = i["pred"]
            cited = p["citations"] if p.get("raw_citations") is None else p["raw_citations"]
            if bad := check_citation_faithfulness({**p, "citations": cited})["ungrounded"]:
                ungrounded.append({**i, "bad": bad})

        lines += [
            f"## System: `{name}`",
            f"- Missed violations: **{len(missed)}**",
            f"- False violations: **{len(false)}**",
            f"- Items with ungrounded citations: **{len(ungrounded)}**",
            f"- Failed calls (not scored): **{len(failed)}**",
            "",
        ]
        for title, cases, gold_violation in (("Missed violations", missed, True), ("False violations", false, False)):
            if not cases:
                continue
            lines += [f"### {title}", ""] + _error_groups(
                cases, [i["gold"] for i in items if is_violation(i["gold"]["gold_label"]) == gold_violation]
            )
            for i in cases[:max_examples]:
                g, p = i["gold"], i["pred"]
                lines.append(
                    f"- `{g['post_id']} {g['claim_id']}` (gold=`{g['gold_label']}`, pred=`{p['pred_label']}`): "
                    f"{g['claim_text'][:140]} | reason: {p.get('reason') or ''}"
                )
            lines.append("")
        if ungrounded:
            lines += ["### Ungrounded citations", ""]
            lines += [f"- `{i['gold']['post_id']} {i['gold']['claim_id']}`: `{i['bad']}`" for i in ungrounded[:max_examples]]
            lines.append("")
        if failed:
            lines += ["### Failed calls", ""]
            lines += [f"- {n}x `{err[:200]}`" for err, n in Counter(i["pred"]["error"] for i in failed).most_common(5)]
            lines.append("")
    return "\n".join(lines)


def write_citation_sample(
    gold_by_system: dict[str, Sequence[dict[str, Any]]],
    predictions_by_system: dict[str, Sequence[dict[str, Any]]],
    path: Path,
    size: int,
    *,
    seed: int = 42,
) -> int:
    """Random claim/citation pairs with an empty `verdict` column (support / contradict / irrelevant)."""
    if path.exists():
        raise SystemExit(f"{path} already exists and may hold manual verdicts. Move it or use another --out-dir.")
    rows = []
    for name, preds in predictions_by_system.items():
        text = {(str(g["post_id"]), str(g["claim_id"])): g["claim_text"] for g in gold_by_system[name]}
        for p in preds:
            source = {c["doc_id"]: c["text"] for c in p.get("retrieved_contexts") or []}
            cited = p.get("citations") if p.get("raw_citations") is None else p["raw_citations"]
            for c in cited or []:
                rows.append({
                    "system": name, "post_id": p["post_id"], "claim_id": p["claim_id"],
                    "claim_text": text[(str(p["post_id"]), str(p["claim_id"]))], "doc_id": c["doc_id"],
                    "quote": c["quote"], "source_text": source.get(c["doc_id"], ""), "verdict": "",
                })
    sample = random.Random(seed).sample(rows, min(size, len(rows)))
    if sample:
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(sample[0]))
            writer.writeheader()
            writer.writerows(sample)
    return len(sample)
