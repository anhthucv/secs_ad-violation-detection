"""Unit tests for Stage 5 Tier-A data loading, leak checks, and Recall>=0.95 threshold calibration (T19)."""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.stage5.calibration import (  # noqa: E402
    build_calibration_report,
    calibrate_threshold_for_recall,
    compute_roc_auc,
    render_markdown_report,
)
from ai.stage5.compare_tier_a import compare_groups, render_comparison_markdown  # noqa: E402
from ai.stage5.data import (  # noqa: E402
    TextSegmenter,
    assert_no_post_overlap,
    load_claim_split,
    load_tokenizer,
)


class Stage5TierATests(unittest.TestCase):
    def test_load_claim_split_supports_jsonl_csv_and_silver_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jl = root / "silver.jsonl"
            jl.write_text(
                "\n".join([
                    json.dumps({
                        "post_id": "fb:1",
                        "platform": "facebookads",
                        "product_category": "xuong_khop",
                        "claim_id": "C1",
                        "claim_text": "Chữa khỏi hẳn thoái hóa khớp sau 7 ngày.",
                        "status": "FLAGGED",
                    }, ensure_ascii=False),
                    json.dumps({
                        "post_id": "tiki:2.3",
                        "platform": "tiki",
                        "domain": "dietary_supplements",
                        "claim_id": "C1",
                        "claim_text": "Thực phẩm này không phải là thuốc.",
                        "status": "NOT_FLAGGED",
                    }, ensure_ascii=False),
                    json.dumps({
                        "post_id": "fb:4",
                        "platform": "facebookads",
                        "claim_id": "C1",
                        "claim_text": "Mờ chữ trên ảnh.",
                        "status": "INDETERMINATE",
                    }, ensure_ascii=False),
                ]) + "\n",
                encoding="utf-8",
            )
            rows = load_claim_split(jl, include_context=True)
            self.assertEqual([r["label_id"] for r in rows], [1, 0, 1])
            self.assertTrue(rows[0]["input_text"].startswith("[facebookads | xuong_khop] "))
            self.assertTrue(rows[1]["input_text"].startswith("[tiki | dietary_supplements] "))

            cs = root / "gold.csv"
            with cs.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["post_id", "claim_id", "claim_text", "label"])
                w.writeheader()
                w.writerow({"post_id": "fb:9", "claim_id": "C1", "claim_text": "Hỗ trợ tiêu hóa.", "label": "COMPLIANT"})
                w.writerow({"post_id": "fb:10", "claim_id": "C1", "claim_text": "Cam kết 100%.", "label": "EXAGGERATED_ABSOLUTE_CLAIM"})
            csv_rows = load_claim_split(cs, include_context=False)
            self.assertEqual([r["label_id"] for r in csv_rows], [0, 1])
            self.assertEqual(csv_rows[0]["input_text"], "Hỗ trợ tiêu hóa.")

    def test_load_claim_split_drops_excluded_rows(self):
        rows = [{"claim_text": "a", "label": "COMPLIANT", "post_scope": "IN_SCOPE"},
                {"claim_text": "b", "label": "", "post_scope": "NOT_AD"},
                {"claim_text": "c", "label": "INVALID_CLAIM"}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            self.assertEqual([r["claim_text"] for r in load_claim_split(path)], ["a"])

    def test_assert_no_post_overlap_catches_leakage(self):
        tr = [{"post_id": "p1"}, {"post_id": "p2"}]
        dv = [{"post_id": "p3"}]
        te = [{"post_id": "p4"}]
        assert_no_post_overlap(tr, dv, te)
        with self.assertRaises(ValueError):
            assert_no_post_overlap(tr, [{"post_id": "p2"}], te)
        with self.assertRaises(ValueError):
            assert_no_post_overlap(tr, dv, [{"post_id": "p1"}])

    def test_calibrate_threshold_for_recall_and_markdown_report(self):
        # 6 positives, 6 negatives
        y_true = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
        y_prob = [0.95, 0.88, 0.82, 0.71, 0.63, 0.42, 0.55, 0.35, 0.25, 0.18, 0.12, 0.05]
        cal = calibrate_threshold_for_recall(y_true, y_prob, target_recall=0.95)
        self.assertTrue(cal["achieved_target"])
        # To get >= 0.95 recall on 6 positives, all 6 positives must pass -> max tau is 0.42
        self.assertEqual(cal["selected_threshold"], 0.42)
        m = cal["selected_metrics"]
        self.assertEqual(m["recall"], 1.0)
        # 6 positives + 1 negative (0.55 >= 0.42) = 7/12 escalated; 5/12 resolved on Tier-A CPU
        self.assertEqual(m["tier_b_escalated_count"], 7)
        self.assertEqual(m["tier_a_resolved_count"], 5)
        self.assertAlmostEqual(compute_roc_auc(y_true, y_prob), 35 / 36, places=5)

        dev_rows = [
            {"post_id": f"d{i}", "claim_id": "C1", "claim_text": f"dev {i}", "label_id": y, "label": "COMPLIANT" if y == 0 else "PROHIBITED_MEDICAL_CLAIM"}
            for i, y in enumerate(y_true)
        ]
        report = build_calibration_report(
            model_name="vinai/phobert-base-v2",
            segmentation="identity",
            dev_rows=dev_rows,
            dev_probs=y_prob,
            test_rows=dev_rows,
            test_probs=y_prob,
            target_recall=0.95,
        )
        md = render_markdown_report(report)
        self.assertIn("T19 PhoBERT Tier-A Classifier Calibration Report", md)
        self.assertIn("0.4200", md)

    def test_identity_segmenter_and_real_pilot_70_15_15_splits(self):
        seg = TextSegmenter(mode="identity")
        self.assertEqual(seg.segment("  Hỗ trợ   sức khỏe  "), "Hỗ trợ sức khỏe")

        split_dir = REPO_ROOT / "data/pilot_100/splits_70_15_15"
        if not (split_dir / "train.jsonl").is_file():
            self.skipTest("Pilot 70/15/15 splits not present in this checkout")

        train_rows = load_claim_split(split_dir / "train.jsonl")
        dev_rows = load_claim_split(split_dir / "dev.jsonl")
        test_rows = load_claim_split(split_dir / "test.jsonl")
        assert_no_post_overlap(train_rows, dev_rows, test_rows)
        self.assertEqual((len(train_rows), len(dev_rows), len(test_rows)), (385, 81, 80))
        self.assertEqual(sum(r["label_id"] for r in train_rows), 135)
        self.assertEqual(sum(r["label_id"] for r in dev_rows), 26)
        self.assertEqual(sum(r["label_id"] for r in test_rows), 27)

    def test_vncorenlp_restores_caller_cwd(self):
        with tempfile.TemporaryDirectory() as tmp:
            seg_dir = Path(tmp) / "vncorenlp"
            (seg_dir / "models" / "wordsegmenter").mkdir(parents=True)
            (seg_dir / "models" / "wordsegmenter" / "wordsegmenter.rdr").write_text("ok", encoding="utf-8")

            class _FakeVnCoreNLP:
                def __init__(self, annotators, save_dir, max_heap_size):
                    os.chdir(save_dir)

                def word_segment(self, text):
                    return [text]

            fake_mod = types.SimpleNamespace(VnCoreNLP=_FakeVnCoreNLP)
            before = os.getcwd()
            with patch.dict(sys.modules, {"py_vncorenlp": fake_mod}):
                seg = TextSegmenter(mode="vncorenlp", segmenter_dir=seg_dir)
            self.assertEqual(os.getcwd(), before)
            self.assertEqual(seg.segment("Hỗ trợ sức khỏe"), "Hỗ trợ sức khỏe")

    def test_load_claim_split_strips_csv_header_whitespace(self):
        with tempfile.TemporaryDirectory() as tmp:
            cs = Path(tmp) / "spaced.csv"
            cs.write_text(
                "    sample_no,post_id,claim_id,claim_text,label\n"
                "7,fb:7,C1,Hỗ trợ tiêu hóa.,COMPLIANT\n",
                encoding="utf-8-sig",
            )
            rows = load_claim_split(cs, include_context=False)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["sample_no"], "7")
            self.assertEqual(rows[0]["label_id"], 0)

    def test_load_tokenizer_selects_slow_for_phobert_and_fast_with_fallback(self):
        calls = []

        class _FakeAutoTokenizer:
            @staticmethod
            def from_pretrained(target, use_fast=True, local_files_only=False):
                calls.append((target, use_fast, local_files_only))
                if target == "broken-fast" and use_fast:
                    raise RuntimeError("no fast tokenizer")
                return ("tok", target, use_fast)

        fake_tf = types.SimpleNamespace(AutoTokenizer=_FakeAutoTokenizer)
        with patch.dict(sys.modules, {"transformers": fake_tf}):
            t1 = load_tokenizer("vinai/phobert-base-v2")
            t2 = load_tokenizer("uitnlp/visobert", local_files_only=True)
            t3 = load_tokenizer("broken-fast")
            with tempfile.TemporaryDirectory() as tmp:
                (Path(tmp) / "config.json").write_text(json.dumps({"model_type": "phobert"}), encoding="utf-8")
                t4 = load_tokenizer(tmp, local_files_only=True)

        self.assertEqual(t1[2], False)
        self.assertEqual(t2[2], True)
        self.assertEqual(t3[2], False)
        self.assertEqual(t4[2], False)
        self.assertEqual(calls[0], ("vinai/phobert-base-v2", False, False))
        self.assertEqual(calls[1], ("uitnlp/visobert", True, True))
        self.assertEqual(calls[2], ("broken-fast", True, False))
        self.assertEqual(calls[3], ("broken-fast", False, False))

    def test_compare_tier_a_aggregates_and_selects_best_strictly_on_dev(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # seed1: better on dev (should win), worse on test
            d1 = root / "s1"
            d2 = root / "s2"
            d3 = root / "svm"
            for d in (d1, d2, d3):
                d.mkdir()
            (d1 / "calibration_report.json").write_text(json.dumps({
                "model_name": "vinai/phobert-base-v2",
                "seed": 42,
                "achieved_target_on_dev": True,
                "threshold_tau": 0.25,
                "dev_roc_auc": 0.91,
                "test_roc_auc": 0.88,
                "dev_metrics_at_tau": {"recall": 0.96, "precision": 0.55, "f1": 0.70, "tier_a_resolved_rate": 0.45, "tier_b_escalation_rate": 0.55},
                "test_metrics_at_tau": {"recall": 0.94, "precision": 0.54, "f1": 0.68, "specificity": 0.48, "accuracy": 0.66, "tier_a_resolved_rate": 0.42, "tier_b_escalation_rate": 0.58},
            }), encoding="utf-8")
            (d2 / "calibration_report.json").write_text(json.dumps({
                "model_name": "vinai/phobert-base-v2",
                "seed": 100,
                "achieved_target_on_dev": True,
                "threshold_tau": 0.20,
                "dev_roc_auc": 0.89,
                "test_roc_auc": 0.93,  # higher test must NOT influence dev selection
                "dev_metrics_at_tau": {"recall": 0.95, "precision": 0.50, "f1": 0.66, "tier_a_resolved_rate": 0.35, "tier_b_escalation_rate": 0.65},
                "test_metrics_at_tau": {"recall": 0.97, "precision": 0.58, "f1": 0.73, "specificity": 0.52, "accuracy": 0.70, "tier_a_resolved_rate": 0.46, "tier_b_escalation_rate": 0.54},
            }), encoding="utf-8")
            (d3 / "calibration_report.json").write_text(json.dumps({
                "model_name": "tfidf-svm",
                "seed": 42,
                "achieved_target_on_dev": True,
                "threshold_tau": 0.30,
                "dev_roc_auc": 0.85,
                "test_roc_auc": 0.84,
                "dev_metrics_at_tau": {"recall": 0.95, "precision": 0.48, "f1": 0.64, "tier_a_resolved_rate": 0.30, "tier_b_escalation_rate": 0.70},
                "test_metrics_at_tau": {"recall": 0.94, "precision": 0.47, "f1": 0.63, "specificity": 0.32, "accuracy": 0.58, "tier_a_resolved_rate": 0.28, "tier_b_escalation_rate": 0.72},
            }), encoding="utf-8")

            res = compare_groups([("phobert_3seed", [d1, d2]), ("tfidf_svm", [d3])], select_best_group="phobert_3seed")
            self.assertEqual(res["best_checkpoint_dir"], str(d1))
            self.assertAlmostEqual(res["groups"][0]["stats"]["test_roc_auc"]["mean"], 0.905, places=4)
            md = render_comparison_markdown(res)
            self.assertIn("Stage 5 Tier-A Model Comparison", md)
            self.assertIn("±", md)
            self.assertIn(str(d1), md)

    @unittest.skipUnless(
        importlib.util.find_spec("sklearn") is not None and importlib.util.find_spec("joblib") is not None,
        "scikit-learn / joblib not installed locally",
    )
    def test_train_tfidf_end_to_end(self):
        from ai.stage5.train_tfidf import train_tfidf

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def _mk(name, start, n):
                p = root / name
                lines = []
                for i in range(n):
                    pos = i % 2 == 0
                    lines.append(json.dumps({
                        "post_id": f"{name}:{start + i}",
                        "platform": "facebookads",
                        "product_category": "tpcn",
                        "claim_id": "C1",
                        "claim_text": "Chữa khỏi hoàn toàn tiểu đường" if pos else "Thực phẩm này không phải thuốc",
                        "label": "PROHIBITED_MEDICAL_CLAIM" if pos else "COMPLIANT",
                    }, ensure_ascii=False))
                p.write_text("\n".join(lines) + "\n", encoding="utf-8")
                return p

            tr = _mk("tr.jsonl", 0, 20)
            dv = _mk("dv.jsonl", 100, 10)
            te = _mk("te.jsonl", 200, 10)
            out = root / "out"
            rep = train_tfidf(train_path=tr, dev_path=dv, test_path=te, out_dir=out, classifier="svm", c_grid=[1.0])
            self.assertIn("threshold_tau", rep)
            self.assertTrue((out / "model.joblib").is_file())
            self.assertTrue((out / "test_predictions.jsonl").is_file())

    def test_train_tfidf_cli_accepts_lgbm(self):
        import io
        from contextlib import redirect_stdout
        from ai.stage5.train_tfidf import main as tfidf_main

        buf = io.StringIO()
        with self.assertRaises(SystemExit) as ctx, redirect_stdout(buf):
            tfidf_main(["--help"])
        self.assertEqual(ctx.exception.code, 0)
        help_text = buf.getvalue()
        self.assertIn("lgbm", help_text)
        self.assertIn("--lgbm-leaves-grid", help_text)
        self.assertIn("--lgbm-reg-grid", help_text)

    @unittest.skipUnless(
        importlib.util.find_spec("sklearn") is not None
        and importlib.util.find_spec("joblib") is not None
        and importlib.util.find_spec("lightgbm") is not None,
        "scikit-learn / joblib / lightgbm not installed locally",
    )
    def test_train_tfidf_lgbm_end_to_end(self):
        from ai.stage5.train_tfidf import train_tfidf

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def _mk(name, start, n):
                p = root / name
                lines = []
                for i in range(n):
                    pos = i % 2 == 0
                    lines.append(json.dumps({
                        "post_id": f"{name}:{start + i}",
                        "platform": "facebookads",
                        "product_category": "tpcn",
                        "claim_id": "C1",
                        "claim_text": "Chữa khỏi hoàn toàn tiểu đường" if pos else "Thực phẩm này không phải thuốc",
                        "label": "PROHIBITED_MEDICAL_CLAIM" if pos else "COMPLIANT",
                    }, ensure_ascii=False))
                p.write_text("\n".join(lines) + "\n", encoding="utf-8")
                return p

            tr = _mk("tr.jsonl", 0, 40)
            dv = _mk("dv.jsonl", 100, 12)
            te = _mk("te.jsonl", 200, 12)
            out = root / "out_lgbm"
            rep = train_tfidf(
                train_path=tr,
                dev_path=dv,
                test_path=te,
                out_dir=out,
                classifier="lgbm",
                lgbm_leaves_grid=[15],
                lgbm_reg_grid=[1.0],
            )
            self.assertEqual(rep["model_name"], "tfidf-lgbm")
            self.assertIn("best_params", rep)
            self.assertTrue((out / "model.joblib").is_file())
            self.assertTrue((out / "test_predictions.jsonl").is_file())


if __name__ == "__main__":
    unittest.main()
