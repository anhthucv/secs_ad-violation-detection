"""Aggregate multi-seed Stage 5 Tier-A runs and compare PhoBERT vs alt Transformer vs TF-IDF vs B2."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _resolve_report_path(raw_path: str) -> tuple[Path, Path]:
    p = Path(raw_path)
    if p.is_dir():
        report_path = p / "calibration_report.json"
        run_dir = p
    else:
        report_path = p
        run_dir = p.parent
    if not report_path.is_file():
        raise FileNotFoundError(f"calibration_report.json not found for {raw_path!r} (looked at {report_path})")
    return run_dir, report_path


def _parse_group_spec(spec: str) -> tuple[str, list[Path]]:
    if "=" not in spec:
        raise ValueError(f"Invalid --group spec {spec!r}; expected name=dir1,dir2,...")
    name, paths_str = spec.split("=", 1)
    dirs = [part.strip() for part in paths_str.split(",") if part.strip()]
    if not name.strip() or not dirs:
        raise ValueError(f"Invalid --group spec {spec!r}; name and at least one path required")
    return name.strip(), [Path(d) for d in dirs]


def _extract_run_metrics(run_dir: Path, report: dict[str, Any]) -> dict[str, Any]:
    dev_m = report.get("dev_metrics_at_tau") or {}
    test_m = report.get("test_metrics_at_tau") or {}
    return {
        "run_dir": str(run_dir),
        "model_name": report.get("model_name", "unknown"),
        "segmentation": report.get("segmentation", "unknown"),
        "seed": report.get("seed"),
        "achieved_target_on_dev": bool(report.get("achieved_target_on_dev", False)),
        "threshold_tau": float(report.get("threshold_tau", 0.5)),
        "dev_roc_auc": float(report.get("dev_roc_auc") or 0.0),
        "test_roc_auc": float(report.get("test_roc_auc") or 0.0),
        "dev_recall": float(dev_m.get("recall") or 0.0),
        "dev_precision": float(dev_m.get("precision") or 0.0),
        "dev_f1": float(dev_m.get("f1") or 0.0),
        "dev_tier_a_resolved_rate": float(dev_m.get("tier_a_resolved_rate") or 0.0),
        "dev_tier_b_escalation_rate": float(dev_m.get("tier_b_escalation_rate") or 0.0),
        "test_recall": float(test_m.get("recall") or 0.0),
        "test_precision": float(test_m.get("precision") or 0.0),
        "test_f1": float(test_m.get("f1") or 0.0),
        "test_specificity": float(test_m.get("specificity") or 0.0),
        "test_accuracy": float(test_m.get("accuracy") or 0.0),
        "test_tier_a_resolved_rate": float(test_m.get("tier_a_resolved_rate") or 0.0),
        "test_tier_b_escalation_rate": float(test_m.get("tier_b_escalation_rate") or 0.0),
    }


def _stat_pair(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0}
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) >= 2 else 0.0
    return {"mean": round(mean, 6), "std": round(std, 6)}


def _dev_rank_key(run: dict[str, Any]) -> tuple[float, float, float, float]:
    """Rank strictly on dev metrics (zero test leakage)."""
    return (
        1.0 if run["achieved_target_on_dev"] else 0.0,
        run["dev_tier_a_resolved_rate"],
        run["dev_roc_auc"],
        run["dev_f1"],
    )


def _fmt_mean_std(stat: dict[str, float], *, pct: bool = False, digits: int = 4, n_runs: int = 1) -> str:
    if pct:
        mean = stat["mean"] * 100.0
        std = stat["std"] * 100.0
        return f"{mean:.1f}%" if n_runs == 1 else f"{mean:.1f}% ± {std:.1f}%"
    if n_runs == 1:
        return f"{stat['mean']:.{digits}f}"
    return f"{stat['mean']:.{digits}f} ± {stat['std']:.{digits}f}"


def compare_groups(
    groups: list[tuple[str, list[Path]]],
    *,
    select_best_group: str | None = None,
) -> dict[str, Any]:
    metric_keys = (
        "dev_roc_auc",
        "test_roc_auc",
        "threshold_tau",
        "dev_recall",
        "dev_tier_a_resolved_rate",
        "test_recall",
        "test_precision",
        "test_f1",
        "test_specificity",
        "test_accuracy",
        "test_tier_a_resolved_rate",
        "test_tier_b_escalation_rate",
    )

    group_summaries: list[dict[str, Any]] = []
    best_checkpoint_dir: str | None = None
    best_checkpoint_info: dict[str, Any] | None = None

    for gname, paths in groups:
        runs: list[dict[str, Any]] = []
        for p in paths:
            run_dir, report_path = _resolve_report_path(str(p))
            report = json.loads(report_path.read_text(encoding="utf-8"))
            runs.append(_extract_run_metrics(run_dir, report))

        stats = {k: _stat_pair([float(r[k]) for r in runs]) for k in metric_keys}
        best_in_group = max(runs, key=_dev_rank_key)

        group_summaries.append(
            {
                "group": gname,
                "n_runs": len(runs),
                "model_name": runs[0]["model_name"],
                "seeds": [r["seed"] for r in runs],
                "stats": stats,
                "best_dev_run": best_in_group,
                "runs": runs,
            }
        )
        if select_best_group and gname == select_best_group:
            best_checkpoint_dir = best_in_group["run_dir"]
            best_checkpoint_info = best_in_group

    return {
        "groups": group_summaries,
        "select_best_group": select_best_group,
        "best_checkpoint_dir": best_checkpoint_dir,
        "best_checkpoint_info": best_checkpoint_info,
    }


def render_comparison_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Stage 5 Tier-A Model Comparison",
        "",
        "## 1. Summary Table (Mean ± Std across seeds)",
        "",
        "| Group | Runs | tau | Dev AUC | Test AUC | Test Recall | Test Precision | Test F1 | Test Spec | Tier-A CPU % | Tier-B GPU % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g in result["groups"]:
        n = g["n_runs"]
        st = g["stats"]
        lines.append(
            f"| `{g['group']}` | {n} "
            f"| {_fmt_mean_std(st['threshold_tau'], n_runs=n)} "
            f"| {_fmt_mean_std(st['dev_roc_auc'], n_runs=n)} "
            f"| {_fmt_mean_std(st['test_roc_auc'], n_runs=n)} "
            f"| {_fmt_mean_std(st['test_recall'], n_runs=n)} "
            f"| {_fmt_mean_std(st['test_precision'], n_runs=n)} "
            f"| {_fmt_mean_std(st['test_f1'], n_runs=n)} "
            f"| {_fmt_mean_std(st['test_specificity'], n_runs=n)} "
            f"| {_fmt_mean_std(st['test_tier_a_resolved_rate'], pct=True, n_runs=n)} "
            f"| {_fmt_mean_std(st['test_tier_b_escalation_rate'], pct=True, n_runs=n)} |"
        )

    lines.extend(
        [
            "",
            "## 2. Per-Seed Breakdown",
            "",
            "| Group | Model | Seed | Dev Target | tau | Dev AUC | Test AUC | Test R | Test P | Test F1 | Tier-A % | Tier-B % |",
            "|---|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for g in result["groups"]:
        for r in g["runs"]:
            seed_txt = str(r["seed"]) if r["seed"] is not None else "n/a"
            hit = "YES" if r["achieved_target_on_dev"] else "NO"
            lines.append(
                f"| `{g['group']}` | `{r['model_name']}` | {seed_txt} | {hit} "
                f"| {r['threshold_tau']:.4f} | {r['dev_roc_auc']:.4f} | {r['test_roc_auc']:.4f} "
                f"| {r['test_recall']:.4f} | {r['test_precision']:.4f} | {r['test_f1']:.4f} "
                f"| {r['test_tier_a_resolved_rate']*100:.1f}% | {r['test_tier_b_escalation_rate']*100:.1f}% |"
            )

    if result.get("best_checkpoint_dir"):
        b = result["best_checkpoint_info"]
        lines.extend(
            [
                "",
                "## 3. Selected Best Checkpoint (strictly on `dev`)",
                "",
                f"- **Group:** `{result['select_best_group']}`",
                f"- **Directory:** `{result['best_checkpoint_dir']}`",
                f"- **Seed:** `{b['seed']}` | **tau:** `{b['threshold_tau']:.4f}` | **Dev AUC:** `{b['dev_roc_auc']:.4f}` | **Dev Tier-A CPU %:** `{b['dev_tier_a_resolved_rate']*100:.1f}%`",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compare Stage 5 Tier-A runs (mean±std across seeds).")
    ap.add_argument(
        "--group",
        nargs="+",
        required=True,
        help="One or more group specs: name=dir1,dir2,... (each dir holds calibration_report.json).",
    )
    ap.add_argument("--select-best-group", default=None, help="Select best seed strictly on dev from this group.")
    ap.add_argument("--write-best-path", type=Path, default=None, help="Write selected best checkpoint dir path to file.")
    ap.add_argument("--out-dir", type=Path, default=Path("ai/checkpoints/gold1000_stage5/comparison"))
    args = ap.parse_args(argv)

    parsed_groups = [_parse_group_spec(spec) for spec in args.group]
    result = compare_groups(parsed_groups, select_best_group=args.select_best_group)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "tier_a_comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "tier_a_comparison.md").write_text(
        render_comparison_markdown(result),
        encoding="utf-8",
    )
    if args.write_best_path and result.get("best_checkpoint_dir"):
        args.write_best_path.parent.mkdir(parents=True, exist_ok=True)
        args.write_best_path.write_text(result["best_checkpoint_dir"] + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "out_dir": str(args.out_dir),
                "groups": [g["group"] for g in result["groups"]],
                "best_checkpoint_dir": result["best_checkpoint_dir"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
