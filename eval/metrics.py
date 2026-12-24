"""T26 evaluation metrics: Binary Recall, 6-class Macro-F1, NFKC Citation Faithfulness, and Cost/Latency."""

from __future__ import annotations

import re
import statistics
import unicodedata
from collections import Counter
from typing import Any, Sequence

from eval.schema import LABELS_6


def _nfkc_collapse(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text or "")).strip().casefold()


def compute_binary_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict[str, Any]:
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must have matching non-empty lengths")
    tp = fp = tn = fn = 0
    for yt, yp in zip(y_true, y_pred):
        if yt == 1 and yp == 1:
            tp += 1
        elif yt == 0 and yp == 1:
            fp += 1
        elif yt == 0 and yp == 0:
            tn += 1
        else:
            fn += 1

    total = len(y_true)
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 1.0
    return {
        "total": total,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "f1": round(f1, 4),
        "specificity": round(specificity, 4),
        "accuracy": round((tp + tn) / total, 4),
    }


def compute_macro_f1(
    gold_labels: Sequence[str],
    pred_labels: Sequence[str],
    *,
    labels: Sequence[str] = LABELS_6,
) -> dict[str, Any]:
    if len(gold_labels) != len(pred_labels) or not gold_labels:
        raise ValueError("gold_labels and pred_labels must have matching non-empty lengths")

    per_class: dict[str, dict[str, Any]] = {}
    confusion: dict[str, dict[str, int]] = {g: {p: 0 for p in labels} for g in labels}

    for g, p in zip(gold_labels, pred_labels):
        g_norm = g if g in confusion else "NEI"
        p_norm = p if p in confusion[g_norm] else "NEI"
        confusion[g_norm][p_norm] += 1

    f1_sum = 0.0
    weighted_f1_sum = 0.0
    active_classes = 0
    correct = sum(1 for g, p in zip(gold_labels, pred_labels) if g == p)
    total = len(gold_labels)

    for lbl in labels:
        tp = confusion[lbl][lbl]
        fn = sum(confusion[lbl].values()) - tp
        fp = sum(confusion[g][lbl] for g in labels) - tp
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / support if support else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_class[lbl] = {
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        if support > 0:
            f1_sum += f1
            weighted_f1_sum += f1 * support
            active_classes += 1

    return {
        "accuracy": round(correct / total, 4),
        "macro_f1": round(f1_sum / max(1, active_classes), 4),
        "weighted_f1": round(weighted_f1_sum / total, 4),
        "active_classes": active_classes,
        "per_class": per_class,
        "confusion_matrix": confusion,
    }


def check_citation_faithfulness(pred: dict[str, Any]) -> dict[str, Any]:
    """Verify each citation `doc_id` exists in `retrieved_contexts` and `quote` is an NFKC substring (S6 rule)."""
    contexts = {
        str(ctx.get("doc_id") or ""): _nfkc_collapse(str(ctx.get("text") or ""))
        for ctx in (pred.get("retrieved_contexts") or [])
        if ctx.get("doc_id")
    }
    citations = list(pred.get("citations") or [])
    if not citations:
        return {"total_citations": 0, "supported_citations": 0, "all_faithful": True, "ungrounded": []}

    supported = 0
    ungrounded: list[dict[str, str]] = []
    for cit in citations:
        did = str(cit.get("doc_id") or "")
        quote_raw = str(cit.get("quote") or "")
        quote_norm = _nfkc_collapse(quote_raw)
        ctx_text = contexts.get(did, "")
        if did in contexts and quote_norm and quote_norm in ctx_text:
            supported += 1
        else:
            ungrounded.append({"doc_id": did, "quote": quote_raw, "reason": "missing_doc_id" if did not in contexts else "quote_not_substring"})

    return {
        "total_citations": len(citations),
        "supported_citations": supported,
        "all_faithful": supported == len(citations),
        "ungrounded": ungrounded,
    }


def summarize_system_predictions(
    system_name: str,
    gold_rows: Sequence[dict[str, Any]],
    pred_rows: Sequence[dict[str, Any]],
    *,
    baseline_total_tokens: int | None = None,
) -> dict[str, Any]:
    """Compute complete T26 metrics aligning gold rows and prediction rows by `(post_id, claim_id)`."""
    pred_map = {(str(p["post_id"]), str(p["claim_id"])): p for p in pred_rows}

    y_true_bin: list[int] = []
    y_pred_bin: list[int] = []
    gold_6: list[str] = []
    pred_6: list[str] = []
    latencies: list[float] = []
    tokens_list: list[int] = []
    escalated_count = 0
    total_citations = 0
    supported_citations = 0
    records_with_citations = 0
    records_all_faithful = 0
    errors = 0

    for g in gold_rows:
        key = (str(g["post_id"]), str(g["claim_id"]))
        p = pred_map.get(key)
        if p is None:
            raise ValueError(f"Missing prediction for post_id={key[0]!r}, claim_id={key[1]!r} in {system_name}")

        y_true_bin.append(int(g["gold_binary"]))
        p_lbl = str(p.get("pred_label") or "NEI")
        p_bin = 0 if p_lbl == "COMPLIANT" else 1
        y_pred_bin.append(p_bin)
        gold_6.append(str(g["gold_label"]))
        pred_6.append(p_lbl)

        latencies.append(float(p.get("latency_ms") or 0.0))
        tokens_list.append(int(p.get("total_tokens") or 0))
        if p.get("escalated_to_tier_b", True):
            escalated_count += 1
        if p.get("error"):
            errors += 1

        faith = check_citation_faithfulness(p)
        if faith["total_citations"] > 0:
            records_with_citations += 1
            total_citations += faith["total_citations"]
            supported_citations += faith["supported_citations"]
            if faith["all_faithful"]:
                records_all_faithful += 1

    bin_m = compute_binary_metrics(y_true_bin, y_pred_bin)
    mc_m = compute_macro_f1(gold_6, pred_6)

    sorted_lat = sorted(latencies)
    total_tokens = sum(tokens_list)
    n = len(gold_rows)
    gpu_savings_pct = None
    if baseline_total_tokens and baseline_total_tokens > 0:
        gpu_savings_pct = round((1.0 - total_tokens / baseline_total_tokens) * 100.0, 2)

    return {
        "system": system_name,
        "total_claims": n,
        "errors": errors,
        "binary_recall": bin_m["recall"],
        "binary_precision": bin_m["precision"],
        "binary_f1": bin_m["f1"],
        "binary_confusion": {"tp": bin_m["tp"], "fp": bin_m["fp"], "tn": bin_m["tn"], "fn": bin_m["fn"]},
        "macro_f1_6class": mc_m["macro_f1"],
        "weighted_f1_6class": mc_m["weighted_f1"],
        "accuracy_6class": mc_m["accuracy"],
        "per_class_6": mc_m["per_class"],
        "citation_faithfulness": round(supported_citations / total_citations, 4) if total_citations else None,
        "citation_totals": {
            "total_citations": total_citations,
            "supported_citations": supported_citations,
            "claims_with_citations": records_with_citations,
            "claims_fully_faithful": records_all_faithful,
        },
        "latency_ms_mean": round(statistics.fmean(sorted_lat), 2) if sorted_lat else 0.0,
        "latency_ms_p50": round(sorted_lat[len(sorted_lat) // 2], 2) if sorted_lat else 0.0,
        "latency_ms_p95": round(sorted_lat[min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))], 2) if sorted_lat else 0.0,
        "total_tokens": total_tokens,
        "avg_tokens_per_claim": round(total_tokens / n, 1) if n else 0.0,
        "tier_b_escalation_rate": round(escalated_count / n, 4) if n else 0.0,
        "tier_a_resolved_rate": round((n - escalated_count) / n, 4) if n else 0.0,
        "gpu_token_savings_vs_single_llm_pct": gpu_savings_pct,
        "pred_label_distribution": dict(Counter(pred_6)),
    }
