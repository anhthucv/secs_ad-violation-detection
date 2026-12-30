"""TF-IDF + Calibrated Linear SVM / Logistic Regression / LightGBM baseline for Stage 5 Tier-A filtering."""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.stage5.calibration import (  # noqa: E402
    build_calibration_report,
    calibrate_threshold_for_recall,
    compute_roc_auc,
    render_markdown_report,
)
from ai.stage5.data import assert_no_post_overlap, load_claim_split  # noqa: E402

log = logging.getLogger("stage5.train_tfidf")


def _write_predictions_jsonl(
    path: Path,
    rows: list[dict[str, Any]],
    probs: list[float],
    threshold: float,
) -> None:
    lines: list[str] = []
    for row, prob in zip(rows, probs):
        p = float(prob)
        lines.append(
            json.dumps(
                {
                    "post_id": row["post_id"],
                    "claim_id": row["claim_id"],
                    "label": row.get("label"),
                    "label_id": int(row["label_id"]),
                    "p_flag": round(p, 6),
                    "pred_label_id": 1 if p >= threshold else 0,
                    "threshold_tau": round(float(threshold), 6),
                },
                ensure_ascii=False,
            )
            + "\n"
        )
    path.write_text("".join(lines), encoding="utf-8")


def _build_pipeline(
    classifier: str,
    *,
    c_val: float = 1.0,
    num_leaves: int = 31,
    reg_lambda: float = 1.0,
    max_features: int = 30000,
    seed: int = 42,
) -> Any:
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, Pipeline
    from sklearn.svm import LinearSVC

    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=2,
                    max_features=max_features,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    sublinear_tf=True,
                    min_df=3,
                    max_features=max_features,
                ),
            ),
        ]
    )

    if classifier == "svm":
        clf: Any = CalibratedClassifierCV(
            LinearSVC(C=c_val, class_weight="balanced", random_state=seed, max_iter=5000),
            cv=5,
            method="sigmoid",
        )
    elif classifier == "logreg":
        clf = LogisticRegression(
            C=c_val,
            class_weight="balanced",
            random_state=seed,
            max_iter=1000,
        )
    elif classifier == "lgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise ImportError(
                "Classifier 'lgbm' requires lightgbm (install with: python -m pip install 'lightgbm>=4.5.0')."
            ) from exc
        clf = LGBMClassifier(
            objective="binary",
            class_weight="balanced",
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=num_leaves,
            min_child_samples=15,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=reg_lambda,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
    else:
        raise ValueError(f"Unsupported classifier: {classifier!r}")

    return Pipeline([("features", features), ("clf", clf)])


def _measure_cpu_latency_ms(pipeline: Any, texts: list[str]) -> dict[str, float]:
    if not texts:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0}
    sample = texts[: min(len(texts), 200)]
    # Warm up
    pipeline.predict_proba(sample[: min(len(sample), 5)])
    per_item_ms: list[float] = []
    for text in sample:
        t0 = time.perf_counter()
        pipeline.predict_proba([text])
        per_item_ms.append((time.perf_counter() - t0) * 1000.0)
    ordered = sorted(per_item_ms)
    return {
        "mean": round(statistics.fmean(ordered), 3),
        "p50": round(ordered[len(ordered) // 2], 3),
        "p95": round(ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))], 3),
    }


def train_tfidf(
    *,
    train_path: Path,
    dev_path: Path,
    test_path: Path | None,
    out_dir: Path,
    classifier: str = "svm",
    c_grid: list[float] | None = None,
    lgbm_leaves_grid: list[int] | None = None,
    lgbm_reg_grid: list[float] | None = None,
    max_features: int = 30000,
    include_context: bool = True,
    target_recall: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    import joblib

    train_path = Path(train_path).resolve()
    dev_path = Path(dev_path).resolve()
    test_path = Path(test_path).resolve() if test_path else None
    out_dir = Path(out_dir).resolve()
    grid = list(c_grid or [0.1, 0.5, 1.0, 2.0, 5.0])
    leaves_grid = list(lgbm_leaves_grid or [15, 31, 63])
    reg_grid = list(lgbm_reg_grid or [1.0, 5.0])

    train_rows = load_claim_split(train_path, include_context=include_context)
    dev_rows = load_claim_split(dev_path, include_context=include_context)
    test_rows = load_claim_split(test_path, include_context=include_context) if test_path else []
    assert_no_post_overlap(train_rows, dev_rows, test_rows)

    x_train = [r["input_text"] for r in train_rows]
    y_train = [int(r["label_id"]) for r in train_rows]
    x_dev = [r["input_text"] for r in dev_rows]
    y_dev = [int(r["label_id"]) for r in dev_rows]
    x_test = [r["input_text"] for r in test_rows] if test_rows else []

    if classifier == "lgbm":
        param_candidates: list[dict[str, Any]] = [
            {"num_leaves": int(nl), "reg_lambda": float(rl)}
            for nl in leaves_grid
            for rl in reg_grid
        ]
    else:
        param_candidates = [{"c_val": float(c_val)} for c_val in grid]

    best_key = (-1.0, -1.0, -1.0, -1.0)
    best_params: dict[str, Any] = dict(param_candidates[0])
    best_pipe: Any = None
    best_dev_probs: list[float] = []
    grid_results: list[dict[str, Any]] = []

    for params in param_candidates:
        pipe = _build_pipeline(
            classifier,
            max_features=max_features,
            seed=seed,
            **params,
        )
        pipe.fit(x_train, y_train)
        dev_probs = [float(p) for p in pipe.predict_proba(x_dev)[:, 1]]
        auc = compute_roc_auc(y_dev, dev_probs) or 0.0
        cal = calibrate_threshold_for_recall(y_dev, dev_probs, target_recall=target_recall)
        m = cal["selected_metrics"]

        entry: dict[str, Any] = (
            {"num_leaves": params["num_leaves"], "reg_lambda": params["reg_lambda"]}
            if classifier == "lgbm"
            else {"C": params["c_val"]}
        )
        entry.update(
            {
                "dev_roc_auc": auc,
                "tau": cal["selected_threshold"],
                "achieved_target": cal["achieved_target"],
                "dev_recall": m["recall"],
                "dev_precision": m["precision"],
                "dev_f1": m["f1"],
                "dev_tier_a_resolved_rate": m["tier_a_resolved_rate"],
                "dev_tier_b_escalation_rate": m["tier_b_escalation_rate"],
            }
        )
        grid_results.append(entry)
        param_str = (
            f"num_leaves={params['num_leaves']} reg_lambda={params['reg_lambda']:.2f}"
            if classifier == "lgbm"
            else f"C={params['c_val']:.3f}"
        )
        log.info(
            "tfidf-%s %s | AUC=%.4f | tau=%.4f | R=%.4f P=%.4f | Tier-A=%.1f%% Tier-B=%.1f%%",
            classifier,
            param_str,
            auc,
            cal["selected_threshold"],
            m["recall"],
            m["precision"],
            m["tier_a_resolved_rate"] * 100,
            m["tier_b_escalation_rate"] * 100,
        )

        # Match `train_tier_a.py` checkpoint ranking strictly on dev
        key = (1.0 if cal["achieved_target"] else 0.0, m["tier_a_resolved_rate"], auc, m["f1"])
        if key > best_key:
            best_key = key
            best_params = dict(params)
            best_pipe = pipe
            best_dev_probs = dev_probs

    assert best_pipe is not None
    best_test_probs = [float(p) for p in best_pipe.predict_proba(x_test)[:, 1]] if x_test else None
    cpu_latency = _measure_cpu_latency_ms(best_pipe, x_test or x_dev)

    n_pos = sum(y_train)
    n_neg = len(y_train) - n_pos
    model_name = f"tfidf-{classifier}"
    extra: dict[str, Any] = {
        "seed": seed,
        "max_features": max_features,
        "grid_results": grid_results,
        "cpu_latency_ms": cpu_latency,
        "train_count": len(train_rows),
        "train_positives": n_pos,
        "train_negatives": n_neg,
        "include_context": include_context,
    }
    if classifier == "lgbm":
        extra["best_params"] = {
            "num_leaves": best_params["num_leaves"],
            "reg_lambda": best_params["reg_lambda"],
        }
    else:
        extra["best_c"] = best_params["c_val"]
        extra["c_grid_results"] = grid_results

    report = build_calibration_report(
        model_name=model_name,
        segmentation="identity",
        dev_rows=dev_rows,
        dev_probs=best_dev_probs,
        test_rows=test_rows if test_rows else None,
        test_probs=best_test_probs,
        target_recall=target_recall,
        extra=extra,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, out_dir / "model.joblib")
    _write_predictions_jsonl(out_dir / "dev_predictions.jsonl", dev_rows, best_dev_probs, report["threshold_tau"])
    if test_rows and best_test_probs is not None:
        _write_predictions_jsonl(out_dir / "test_predictions.jsonl", test_rows, best_test_probs, report["threshold_tau"])

    train_cfg: dict[str, Any] = {
        "model_name": model_name,
        "classifier": classifier,
        "seed": seed,
        "max_features": max_features,
        "segmentation": "identity",
        "include_context": include_context,
        "target_recall": target_recall,
        "threshold_tau": report["threshold_tau"],
        "cpu_latency_ms": cpu_latency,
    }
    if classifier == "lgbm":
        train_cfg["best_params"] = extra["best_params"]
    else:
        train_cfg["best_c"] = extra["best_c"]

    (out_dir / "train_config.json").write_text(
        json.dumps(train_cfg, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "calibration_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "calibration_report.md").write_text(
        render_markdown_report(report),
        encoding="utf-8",
    )
    return report


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Train TF-IDF + SVM/LogReg/LightGBM Tier-A baseline and calibrate tau.")
    ap.add_argument("--train", type=Path, default=Path("data/gold_1000/splits_70_15_15/train.jsonl"))
    ap.add_argument("--dev", type=Path, default=Path("data/gold_1000/splits_70_15_15/dev.jsonl"))
    ap.add_argument("--test", type=Path, default=Path("data/gold_1000/splits_70_15_15/test.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("ai/checkpoints/tfidf-svm-tier-a"))
    ap.add_argument("--classifier", choices=["svm", "logreg", "lgbm"], default="svm")
    ap.add_argument("--c-grid", type=float, nargs="+", default=[0.1, 0.5, 1.0, 2.0, 5.0])
    ap.add_argument("--lgbm-leaves-grid", type=int, nargs="+", default=[15, 31, 63])
    ap.add_argument("--lgbm-reg-grid", type=float, nargs="+", default=[1.0, 5.0])
    ap.add_argument("--max-features", type=int, default=30000)
    ap.add_argument("--no-context", action="store_true")
    ap.add_argument("--target-recall", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    report = train_tfidf(
        train_path=args.train,
        dev_path=args.dev,
        test_path=args.test if args.test and str(args.test).lower() != "none" else None,
        out_dir=args.out_dir,
        classifier=args.classifier,
        c_grid=args.c_grid,
        lgbm_leaves_grid=args.lgbm_leaves_grid,
        lgbm_reg_grid=args.lgbm_reg_grid,
        max_features=args.max_features,
        include_context=not args.no_context,
        target_recall=args.target_recall,
        seed=args.seed,
    )
    summary: dict[str, Any] = {
        "model_name": report["model_name"],
        "threshold_tau": report["threshold_tau"],
        "dev_roc_auc": report["dev_roc_auc"],
        "test_roc_auc": report.get("test_roc_auc"),
        "dev_metrics_at_tau": report["dev_metrics_at_tau"],
        "test_metrics_at_tau": report.get("test_metrics_at_tau"),
        "cpu_latency_ms": report["cpu_latency_ms"],
    }
    if "best_params" in report:
        summary["best_params"] = report["best_params"]
    if "best_c" in report:
        summary["best_c"] = report["best_c"]
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
