"""Unit tests for Stage 5 Tier-A data loading, leak checks, and Recall>=0.95 threshold calibration (T19)."""

from __future__ import annotations

import csv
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

from ai.stage5.build_qwen_sft import make_sample, select_rows  # noqa: E402
from ai.stage5.calibration import (  # noqa: E402
    build_calibration_report,
    calibrate_threshold_for_recall,
    compute_roc_auc,
    render_markdown_report,
)
from ai.stage5.data import (  # noqa: E402
    TextSegmenter,
    assert_no_post_overlap,
    load_claim_split,
)
from ai.stage5.train_qwen_lora import parse_answer, score  # noqa: E402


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


class QwenLoraDataTests(unittest.TestCase):
    def _row(self, post, cid, text, label):
        return {"post_id": post, "claim_id": cid, "claim_text": text, "annotator": label, "product_category": "tieu_hoa"}

    def test_train_never_shares_text_with_other_splits(self):
        gold = [
            self._row("a", "1", "Chữa dạ dày", "PROHIBITED_MEDICAL_CLAIM"),
            self._row("a", "2", "Chữa  DẠ DÀY", "PROHIBITED_MEDICAL_CLAIM"),
            self._row("a", "3", "Có trong test", "COMPLIANT"),
            self._row("a", "4", "Hai nhãn", "COMPLIANT"),
            self._row("a", "5", "Hai nhãn", "NEI"),
            self._row("a", "6", "Mua ngay", "INVALID_CLAIM"),
            self._row("d", "1", "Câu dev", "COMPLIANT"),
            self._row("t", "1", "có trong test", "COMPLIANT"),
        ]
        rows = select_rows(gold, {"train": ["a"], "dev": ["d"], "test": ["t"]})
        self.assertEqual([r["claim_id"] for r in rows["train"]], ["1"])
        self.assertEqual([r["post_id"] for r in rows["dev"]], ["d"])

    def test_missing_reference_law_replaces_a_distractor_only_in_train(self):
        texts = {k: f"luật {k}" for k in "xyzg"}
        row = self._row("a", "1", "Chữa dạ dày, gọi 0912345678", "PROHIBITED_MEDICAL_CLAIM")
        s = make_sample(row, ["x", "y", "z"], ["CHUA_BENH"], ["g"], texts, train=True)
        answer = json.loads(s["messages"][-1]["content"])
        self.assertEqual((len(s["law_ids"]), [s["law_ids"][i - 1] for i in answer["dieu_luat"]]), (3, ["g"]))
        self.assertNotIn("0912345678", s["messages"][1]["content"])
        self.assertEqual(make_sample(row, ["x", "y", "z"], [], ["g"], texts, train=False)["law_ids"], ["x", "y", "z"])
        self.assertIsNone(make_sample(row, ["x"], [], [], texts, train=True))

    def test_score_counts_uncited_violations_as_missing_evidence(self):
        self.assertEqual(parse_answer('{"nhan": "NHU_THUOC", "dieu_luat": [9]}', 3), ("THIEU_CAN_CU", []))
        self.assertEqual(parse_answer("không phải JSON", 3), ("THIEU_CAN_CU", []))
        samples = [{"label": lb, "law_ids": ["x", "g"], "gold_laws": gl} for lb, gl in (("NHU_THUOC", ["g"]), ("HOP_LE", []))]
        r = score(samples, ['{"nhan": "NHU_THUOC", "dieu_luat": [2]}', '{"nhan": "PHONG_DAI", "dieu_luat": [1]}'])
        self.assertEqual((r["accuracy"], r["violations_flagged"], r["false_alarms"], r["cites_reference_law"]), (0.5, [1, 1], [1, 1], [1, 1]))


if __name__ == "__main__":
    unittest.main()
