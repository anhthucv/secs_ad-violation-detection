"""T26 evaluation metrics: Binary Recall, 6-class Macro-F1, NFKC Citation Faithfulness, and Cost/Latency."""

from __future__ import annotations

import math
import random
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from typing import Any, Callable, Sequence

from ai.stage5.calibration import compute_roc_auc
from eval.schema import LABELS_6, POST_CLAIM_ID, is_violation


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


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile, `q` in (0, 1]."""
    ordered = sorted(values)
    return round(ordered[max(0, math.ceil(q * len(ordered)) - 1)], 2) if ordered else 0.0


def compute_pr_auc(y_true: Sequence[int], y_prob: Sequence[float]) -> float | None:
    """Average precision; tied scores share one threshold."""
    n_pos = sum(y_true)
    if not n_pos:
        return None
    by_score: dict[float, list[int]] = defaultdict(list)
    for y, p in zip(y_true, y_prob):
        by_score[p].append(y)
    tp = seen = 0
    ap = 0.0
    for score in sorted(by_score, reverse=True):
        hits = sum(by_score[score])
        tp += hits
        seen += len(by_score[score])
        ap += hits / n_pos * tp / seen
    return round(ap, 4)


def compute_ece(y_true: Sequence[int], y_prob: Sequence[float], bins: int = 10) -> float | None:
    """Expected calibration error of the positive-class probability."""
    if not y_true:
        return None
    groups: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for y, p in zip(y_true, y_prob):
        groups[min(int(p * bins), bins - 1)].append((y, p))
    gap = sum(abs(sum(y for y, _ in g) - sum(p for _, p in g)) for g in groups.values())
    return round(gap / len(y_true), 4)


def mcnemar_exact(only_a_right: int, only_b_right: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = only_a_right + only_b_right
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a_right, only_b_right) + 1))
    return round(min(1.0, 2 * tail / 2**n), 6)


def bootstrap_ci(
    groups: Sequence[Sequence[Any]],
    stats: dict[str, Callable[[list[Any]], float]],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, list[float]]:
    """95% percentile intervals, resampling whole posts because claims of one post are not independent."""
    rng = random.Random(seed)
    draws: dict[str, list[float]] = {name: [] for name in stats}
    for _ in range(n_boot):
        sample = [item for g in rng.choices(groups, k=len(groups)) for item in g]
        for name, fn in stats.items():
            draws[name].append(fn(sample))
    out = {}
    for name, values in draws.items():
        values.sort()
        out[name] = [round(values[int(0.025 * n_boot)], 4), round(values[int(0.975 * n_boot) - 1], 4)]
    return out


def align_predictions(
    system_name: str, gold_rows: Sequence[dict[str, Any]], pred_rows: Sequence[dict[str, Any]]
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    pred_map = {(str(p["post_id"]), str(p["claim_id"])): p for p in pred_rows}
    pairs = []
    for g in gold_rows:
        key = (str(g["post_id"]), str(g["claim_id"]))
        if key not in pred_map:
            raise ValueError(f"Missing prediction for post_id={key[0]!r}, claim_id={key[1]!r} in {system_name}")
        pairs.append((g, pred_map[key]))
    return pairs


def post_outcomes(
    pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]], *, post_text_only: bool = False
) -> dict[str, tuple[int, int]]:
    """`post_id -> (gold, predicted)`: 1 when the post has a violating claim. Posts with a failed claim are left out.

    `post_text_only` ignores predictions on OCR/ASR claims (ablation A2); the gold side keeps every claim.
    """
    failed = {g["post_id"] for g, p in pairs if p.get("error")}
    out: dict[str, tuple[int, int]] = {}
    for g, p in pairs:
        if g["post_id"] in failed:
            continue
        gold, pred = out.get(g["post_id"], (0, 0))
        used = not post_text_only or g.get("claim_source") == "post_text"
        out[g["post_id"]] = (
            gold | is_violation(g["gold_label"]),
            pred | (used and is_violation(p["pred_label"])),
        )
    return {k: (int(a), int(b)) for k, (a, b) in out.items()}


def _binary(items: Sequence[tuple[int, int]]) -> dict[str, Any]:
    return compute_binary_metrics([g for g, _ in items], [p for _, p in items])


def _short(m: dict[str, Any]) -> dict[str, Any]:
    return {k: m[k] for k in ("total", "recall", "precision", "f1", "tp", "fp", "tn", "fn")}


def _citation_totals(preds: Sequence[dict[str, Any]], field: str) -> dict[str, Any]:
    checks = [
        check_citation_faithfulness({**p, "citations": p["citations"] if p.get(field) is None else p[field]})
        for p in preds
    ]
    cited = [c for c in checks if c["total_citations"]]
    total = sum(c["total_citations"] for c in cited)
    supported = sum(c["supported_citations"] for c in cited)
    return {
        "faithfulness": round(supported / total, 4) if total else None,
        "total_citations": total,
        "supported_citations": supported,
        "claims_with_citations": len(cited),
        "claims_fully_faithful": sum(c["all_faithful"] for c in cited),
    }


def summarize_system_predictions(
    system_name: str,
    gold_rows: Sequence[dict[str, Any]],
    pred_rows: Sequence[dict[str, Any]],
    *,
    baseline_avg_tokens: float | None = None,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Compute T26 metrics for one system. Failed calls are counted in `errors` and left out of every quality metric."""
    pairs = align_predictions(system_name, gold_rows, pred_rows)
    ok = [(g, p) for g, p in pairs if not p.get("error")]
    n, n_ok = len(pairs), len(ok)
    out: dict[str, Any] = {
        "system": system_name,
        "unit": "post" if pairs[0][0]["claim_id"] == POST_CLAIM_ID else "claim",
        "total_claims": n,
        "errors": n - n_ok,
        "error_rate": round((n - n_ok) / n, 4),
    }
    if not ok:
        return out
    claim_level = out["unit"] == "claim"
    six_class = claim_level and not any(p.get("binary_only") for _, p in ok)
    preds = [p for _, p in ok]

    by_post: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for g, p in ok:
        by_post[g["post_id"]].append((g["gold_label"], p["pred_label"]))
    label_pairs = [pair for group in by_post.values() for pair in group]
    violation = lambda items: _binary([(int(is_violation(g)), int(is_violation(p))) for g, p in items])  # noqa: E731
    macro = lambda items: compute_macro_f1([g for g, _ in items], [p for _, p in items])  # noqa: E731

    if claim_level:
        # Tier A's target: NEI counts as flagged because it also needs a closer look.
        flagged = _binary([(int(g["gold_binary"]), int(p["pred_label"] != "COMPLIANT")) for g, p in ok])
        out.update({
            "binary_recall": flagged["recall"],
            "binary_precision": flagged["precision"],
            "binary_f1": flagged["f1"],
            "binary_confusion": {k: flagged[k] for k in ("tp", "fp", "tn", "fn")},
            "violation": _short(violation(label_pairs)),
        })
        stats = {
            "violation_recall": lambda items: violation(items)["recall"],
            "violation_f1": lambda items: violation(items)["f1"],
        }
        if six_class:
            mc = macro(label_pairs)
            out.update({
                "macro_f1_6class": mc["macro_f1"],
                "weighted_f1_6class": mc["weighted_f1"],
                "accuracy_6class": mc["accuracy"],
                "per_class_6": mc["per_class"],
                "nei": mc["per_class"]["NEI"],
                "confusion_matrix": mc["confusion_matrix"],
            })
            stats["macro_f1_6class"] = lambda items: macro(items)["macro_f1"]
        out["ci95"] = bootstrap_ci(list(by_post.values()), stats, n_boot=n_boot)

    posts = post_outcomes(pairs)
    if posts:
        out["post_level"] = _short(_binary(list(posts.values())))
        out.setdefault("ci95", {}).update(bootstrap_ci(
            [[v] for v in posts.values()],
            {"post_recall": lambda items: _binary(items)["recall"], "post_f1": lambda items: _binary(items)["f1"]},
            n_boot=n_boot,
        ))
        if claim_level:
            out["without_ocr_asr"] = {
                "post_level": _short(_binary(list(post_outcomes(pairs, post_text_only=True).values()))),
                "claims_used": sum(g.get("claim_source") == "post_text" for g, _ in ok),
                "nei_predicted": sum(p["pred_label"] == "NEI" for g, p in ok if g.get("claim_source") == "post_text"),
            }

    scored = [(g, p) for g, p in pairs if p.get("tier_a_p_flag") is not None]
    if scored:
        y = [int(g["gold_binary"]) for g, _ in scored]
        probs = [float(p["tier_a_p_flag"]) for _, p in scored]
        cleared = [g for g, p in scored if p["pred_label"] == "COMPLIANT" and not p["escalated_to_tier_b"]]
        out["tier_a"] = {
            "roc_auc": compute_roc_auc(y, probs),
            "pr_auc": compute_pr_auc(y, probs),
            "ece": compute_ece(y, probs),
            "cleared_rate": round(len(cleared) / len(scored), 4),
            "missed_violations": sum(is_violation(g["gold_label"]) for g in cleared),
            "missed_nei": sum(g["gold_label"] == "NEI" for g in cleared),
        }

    guarded = [p for p in preds if p.get("raw_citations") is not None]
    if guarded:
        out["guardrail"] = {
            "claims_checked": len(guarded),
            "changed_to_nei_rate": round(sum(bool(p.get("original_pred_label")) for p in guarded) / len(guarded), 4),
            "citations_after": _citation_totals(guarded, "citations"),
        }

    # What the model itself cited: after the guardrail this is ~100% by construction.
    raw = _citation_totals(preds, "raw_citations")
    latencies = [float(p.get("latency_ms") or 0.0) for p in preds]
    stages: dict[str, list[float]] = defaultdict(list)
    for p in preds:
        for stage, ms in (p.get("stage_ms") or {}).items():
            stages[stage].append(ms)
    total_tokens = sum(int(p.get("total_tokens") or 0) for p in preds)
    avg_tokens = total_tokens / n_ok
    split_known = [p for p in preds if p.get("prompt_tokens") is not None]
    escalated = sum(bool(p.get("escalated_to_tier_b", True)) for p in preds)
    out.update({
        "citation_faithfulness": raw.pop("faithfulness"),
        "citation_totals": raw,
        "latency_ms_mean": round(statistics.fmean(latencies), 2),
        "latency_ms_p50": percentile(latencies, 0.50),
        "latency_ms_p95": percentile(latencies, 0.95),
        "latency_ms_p99": percentile(latencies, 0.99),
        "stage_latency_ms": {
            k: {"calls": len(v), "p50": percentile(v, 0.50), "p95": percentile(v, 0.95)} for k, v in stages.items()
        },
        "total_tokens": total_tokens,
        "prompt_tokens": sum(p["prompt_tokens"] for p in split_known) if split_known else None,
        "completion_tokens": sum(p["completion_tokens"] for p in split_known) if split_known else None,
        "avg_tokens_per_claim": round(avg_tokens, 1),
        "tier_b_escalation_rate": round(escalated / n_ok, 4),
        "tier_a_resolved_rate": round((n_ok - escalated) / n_ok, 4),
        "gpu_token_savings_vs_single_llm_pct": (
            round((1.0 - avg_tokens / baseline_avg_tokens) * 100.0, 2) if claim_level and baseline_avg_tokens else None
        ),
        "pred_label_distribution": dict(Counter(p["pred_label"] for p in preds)),
    })
    return out


def compare_systems(
    pairs_by_system: dict[str, Sequence[tuple[dict[str, Any], dict[str, Any]]]],
) -> list[dict[str, Any]]:
    """Pairwise McNemar tests on right/wrong violation verdicts, over the items both systems answered."""
    right: dict[str, dict[str, dict[Any, bool]]] = {"claim": {}, "post": {}}
    for name, pairs in pairs_by_system.items():
        right["post"][name] = {k: g == p for k, (g, p) in post_outcomes(pairs).items()}
        if pairs[0][0]["claim_id"] != POST_CLAIM_ID:
            right["claim"][name] = {
                (g["post_id"], g["claim_id"]): is_violation(g["gold_label"]) == is_violation(p["pred_label"])
                for g, p in pairs
                if not p.get("error")
            }
    rows = []
    for level, by_name in right.items():
        for a, b in combinations(by_name, 2):
            common = by_name[a].keys() & by_name[b].keys()
            only_a = sum(by_name[a][k] and not by_name[b][k] for k in common)
            only_b = sum(by_name[b][k] and not by_name[a][k] for k in common)
            rows.append({
                "level": level, "a": a, "b": b, "n": len(common),
                "only_a_right": only_a, "only_b_right": only_b, "p_value": mcnemar_exact(only_a, only_b),
            })
    return rows
