"""Threshold calibration (`Recall >= 0.95`) and Tier-A -> Tier-B escalation metrics for T19."""

from __future__ import annotations

from typing import Any, Sequence


def compute_binary_metrics(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    threshold: float,
) -> dict[str, Any]:
    """Compute binary classification and Cascade Tier-A/Tier-B routing metrics at `threshold`."""
    if len(y_true) != len(y_prob) or not y_true:
        raise ValueError("y_true and y_prob must have identical non-empty lengths")

    tp = fp = tn = fn = 0
    for yt, yp in zip(y_true, y_prob):
        pred = 1 if yp >= threshold else 0
        if yt == 1 and pred == 1:
            tp += 1
        elif yt == 0 and pred == 1:
            fp += 1
        elif yt == 0 and pred == 0:
            tn += 1
        else:
            fn += 1

    total = len(y_true)
    pos = tp + fn
    neg = tn + fp
    recall = tp / pos if pos else 1.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    specificity = tn / neg if neg else 1.0
    accuracy = (tp + tn) / total
    escalated = tp + fp
    resolved = tn + fn

    return {
        "threshold": round(float(threshold), 6),
        "total": total,
        "positives": pos,
        "negatives": neg,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "recall": round(recall, 6),
        "precision": round(precision, 6),
        "f1": round(f1, 6),
        "specificity": round(specificity, 6),
        "accuracy": round(accuracy, 6),
        "tier_b_escalated_count": escalated,
        "tier_b_escalation_rate": round(escalated / total, 6),
        "tier_a_resolved_count": resolved,
        "tier_a_resolved_rate": round(resolved / total, 6),
    }


def compute_roc_auc(y_true: Sequence[int], y_prob: Sequence[float]) -> float | None:
    """Compute ROC-AUC using average-rank Mann-Whitney U statistic without external deps."""
    n = len(y_true)
    if n != len(y_prob) or n == 0:
        return None
    n_pos = sum(1 for y in y_true if y == 1)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return None

    paired = sorted(zip(y_prob, y_true), key=lambda item: item[0])
    rank_sum_pos = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and paired[j][0] == paired[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        pos_in_tie = sum(1 for k in range(i, j) if paired[k][1] == 1)
        rank_sum_pos += pos_in_tie * avg_rank
        i = j

    auc = (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return round(auc, 6)


def calibrate_threshold_for_recall(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    *,
    target_recall: float = 0.95,
) -> dict[str, Any]:
    """Select the highest threshold `tau` achieving `recall >= target_recall` (minimizing Tier-B load)."""
    if len(y_true) != len(y_prob) or not y_true:
        raise ValueError("y_true and y_prob must have identical non-empty lengths")

    candidates = sorted({round(float(p), 6) for p in y_prob} | {0.0, 0.5, 1.0} | {i / 200.0 for i in range(1, 200)})
    passing: list[dict[str, Any]] = []
    all_evals: list[dict[str, Any]] = []

    for thr in candidates:
        metrics = compute_binary_metrics(y_true, y_prob, thr)
        all_evals.append(metrics)
        if metrics["recall"] >= target_recall:
            passing.append(metrics)

    if passing:
        # Highest threshold -> maximum Tier-A resolution rate while preserving Recall >= target_recall
        best = max(passing, key=lambda m: (m["threshold"], m["tier_a_resolved_rate"], m["precision"], m["recall"]))
        achieved = True
    else:
        best = max(all_evals, key=lambda m: (m["recall"], m["tier_a_resolved_rate"], m["threshold"]))
        achieved = False

    return {
        "target_recall": target_recall,
        "achieved_target": achieved,
        "selected_threshold": best["threshold"],
        "selected_metrics": best,
    }


def build_calibration_report(
    *,
    model_name: str,
    segmentation: str,
    dev_rows: Sequence[dict[str, Any]],
    dev_probs: Sequence[float],
    test_rows: Sequence[dict[str, Any]] | None = None,
    test_probs: Sequence[float] | None = None,
    target_recall: float = 0.95,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build full JSON report with calibrated `tau`, operating points, test metrics, and FN diagnostics."""
    dev_y = [int(r["label_id"]) for r in dev_rows]
    cal = calibrate_threshold_for_recall(dev_y, dev_probs, target_recall=target_recall)
    tau = cal["selected_threshold"]

    operating_points = {
        "default_0.50": compute_binary_metrics(dev_y, dev_probs, 0.50),
        "recall_0.90": calibrate_threshold_for_recall(dev_y, dev_probs, target_recall=0.90)["selected_metrics"],
        f"target_recall_{target_recall:.2f}": cal["selected_metrics"],
        "recall_0.98": calibrate_threshold_for_recall(dev_y, dev_probs, target_recall=0.98)["selected_metrics"],
        "recall_1.00": calibrate_threshold_for_recall(dev_y, dev_probs, target_recall=1.00)["selected_metrics"],
    }

    report: dict[str, Any] = {
        "model_name": model_name,
        "segmentation": segmentation,
        "target_recall": target_recall,
        "threshold_tau": tau,
        "achieved_target_on_dev": cal["achieved_target"],
        "dev_roc_auc": compute_roc_auc(dev_y, dev_probs),
        "dev_metrics_at_tau": cal["selected_metrics"],
        "dev_metrics_at_0_50": operating_points["default_0.50"],
        "dev_operating_points": operating_points,
        "dev_false_negatives": [
            {
                "post_id": row["post_id"],
                "claim_id": row["claim_id"],
                "label": row.get("label"),
                "p_flag": round(float(prob), 6),
                "claim_text": row["claim_text"],
            }
            for row, prob in zip(dev_rows, dev_probs)
            if int(row["label_id"]) == 1 and prob < tau
        ],
    }

    if test_rows and test_probs is not None and len(test_rows) == len(test_probs):
        test_y = [int(r["label_id"]) for r in test_rows]
        report["test_roc_auc"] = compute_roc_auc(test_y, test_probs)
        report["test_metrics_at_tau"] = compute_binary_metrics(test_y, test_probs, tau)
        report["test_metrics_at_0_50"] = compute_binary_metrics(test_y, test_probs, 0.50)
        report["test_false_negatives"] = [
            {
                "post_id": row["post_id"],
                "claim_id": row["claim_id"],
                "label": row.get("label"),
                "p_flag": round(float(prob), 6),
                "claim_text": row["claim_text"],
            }
            for row, prob in zip(test_rows, test_probs)
            if int(row["label_id"]) == 1 and prob < tau
        ]

    if extra:
        report.update(extra)
    return report


def render_markdown_report(report: dict[str, Any]) -> str:
    """Format a human-readable Markdown report of `tau` and Tier-A -> Tier-B escalation rate."""
    dev_m = report["dev_metrics_at_tau"]
    lines = [
        "# T19 PhoBERT Tier-A Classifier Calibration Report",
        "",
        f"- **Base model:** `{report['model_name']}` (segmentation: `{report['segmentation']}`)",
        f"- **Target Recall:** `{report['target_recall']:.2f}` | **Calibrated Threshold (`tau`):** `{report['threshold_tau']:.4f}`",
        f"- **Dev ROC-AUC:** `{report.get('dev_roc_auc')}`",
        f"- **Dev Recall @ tau:** `{dev_m['recall']:.4f}` ({dev_m['tp']}/{dev_m['positives']})",
        f"- **Dev Precision @ tau:** `{dev_m['precision']:.4f}` | **F1 @ tau:** `{dev_m['f1']:.4f}`",
        f"- **Dev Escalated to Tier B (`p_flag >= tau`):** `{dev_m['tier_b_escalation_rate']*100:.2f}%` ({dev_m['tier_b_escalated_count']}/{dev_m['total']})",
        f"- **Dev Resolved at Tier A CPU (`p_flag < tau`):** `{dev_m['tier_a_resolved_rate']*100:.2f}%` ({dev_m['tier_a_resolved_count']}/{dev_m['total']})",
    ]
    if "test_metrics_at_tau" in report:
        tm = report["test_metrics_at_tau"]
        lines.extend([
            f"- **Test ROC-AUC:** `{report.get('test_roc_auc')}`",
            f"- **Test Recall @ tau:** `{tm['recall']:.4f}` ({tm['tp']}/{tm['positives']}) | **Precision:** `{tm['precision']:.4f}` | **F1:** `{tm['f1']:.4f}`",
            f"- **Test Escalated to Tier B:** `{tm['tier_b_escalation_rate']*100:.2f}%` ({tm['tier_b_escalated_count']}/{tm['total']})",
            f"- **Test Resolved at Tier A CPU:** `{tm['tier_a_resolved_rate']*100:.2f}%` ({tm['tier_a_resolved_count']}/{tm['total']})",
        ])

    lines.extend([
        "",
        "## Dev Operating Points",
        "",
        "| Operating Point | tau | Recall | Precision | F1 | Tier-B Escalation (%) | Tier-A CPU Resolved (%) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for name, m in report["dev_operating_points"].items():
        lines.append(
            f"| `{name}` | {m['threshold']:.4f} | {m['recall']:.4f} | {m['precision']:.4f} | "
            f"{m['f1']:.4f} | {m['tier_b_escalation_rate']*100:.2f}% | {m['tier_a_resolved_rate']*100:.2f}% |"
        )
    lines.append("")
    return "\n".join(lines)
