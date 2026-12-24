"""Unit tests for T26 evaluation metrics, NFKC citation faithfulness, plug-in runners, and reports."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.metrics import check_citation_faithfulness, compute_macro_f1, summarize_system_predictions  # noqa: E402
from eval.run_benchmark import evaluate_prediction_sets  # noqa: E402
from eval.runners import CascadeRunner, RagLLMRunner, SingleLLMRunner  # noqa: E402
from eval.schema import load_gold_claims  # noqa: E402


class _FakeHTTPResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class EvalHarnessTests(unittest.TestCase):
    def test_macro_f1_and_nfkc_citation_faithfulness(self):
        mc = compute_macro_f1(
            ["COMPLIANT", "PROHIBITED_MEDICAL_CLAIM", "EXAGGERATED_ABSOLUTE_CLAIM"],
            ["COMPLIANT", "PROHIBITED_MEDICAL_CLAIM", "COMPLIANT"],
        )
        self.assertEqual(mc["active_classes"], 3)
        self.assertAlmostEqual(mc["accuracy"], 2 / 3, places=4)

        good = check_citation_faithfulness({
            "retrieved_contexts": [{"doc_id": "NĐ15-Đ27", "text": "Cấm quảng cáo TPBVSK gây hiểu nhầm như thuốc chữa bệnh."}],
            "citations": [{"doc_id": "NĐ15-Đ27", "quote": "gây hiểu nhầm như thuốc chữa bệnh"}],
        })
        self.assertTrue(good["all_faithful"])
        self.assertEqual(good["supported_citations"], 1)

        bad = check_citation_faithfulness({
            "retrieved_contexts": [{"doc_id": "NĐ15-Đ27", "text": "Cấm quảng cáo TPBVSK."}],
            "citations": [
                {"doc_id": "FAKE-ID", "quote": "Cấm quảng cáo"},
                {"doc_id": "NĐ15-Đ27", "quote": "bịa thêm câu không có trong luật"},
            ],
        })
        self.assertFalse(bad["all_faithful"])
        self.assertEqual(len(bad["ungrounded"]), 2)

    def test_runners_and_benchmark_reports_end_to_end(self):
        gold = [
            {
                "post_id": "fb:1",
                "claim_id": "C1",
                "platform": "facebookads",
                "product_category": "xuong_khop",
                "claim_text": "Chữa khỏi hẳn thoái hóa khớp sau 7 ngày.",
                "gold_label": "PROHIBITED_MEDICAL_CLAIM",
                "gold_binary": 1,
            },
            {
                "post_id": "tiki:2",
                "claim_id": "C1",
                "platform": "tiki",
                "domain": "dietary_supplements",
                "claim_text": "Thực phẩm này không phải là thuốc.",
                "gold_label": "COMPLIANT",
                "gold_binary": 0,
            },
        ]

        llm_ok = {
            "choices": [{"message": {"content": json.dumps({"pred_label": "PROHIBITED_MEDICAL_CLAIM", "reason": "chữa khỏi", "citations": []})}}],
            "usage": {"total_tokens": 200},
        }
        llm_comp = {
            "choices": [{"message": {"content": json.dumps({"pred_label": "COMPLIANT", "reason": "disclaimer", "citations": []})}}],
            "usage": {"total_tokens": 180},
        }

        single = SingleLLMRunner(vllm_base_url="http://127.0.0.1:8000/v1", vllm_model="Qwen")
        with patch(
            "eval.runners.urlopen",
            side_effect=[
                _FakeHTTPResp(json.dumps(llm_ok).encode("utf-8")),
                _FakeHTTPResp(json.dumps(llm_comp).encode("utf-8")),
            ],
        ):
            single_preds = single.predict_all(gold)

        rag_resp_1 = {"evidences": [{"doc_id": "ND15-27", "text": "Không quảng cáo như thuốc chữa bệnh."}]}
        llm_rag_1 = {
            "choices": [{"message": {"content": json.dumps({"pred_label": "PROHIBITED_MEDICAL_CLAIM", "reason": "điều trị", "citations": [{"doc_id": "ND15-27", "quote": "như thuốc chữa bệnh"}]})}}],
            "usage": {"total_tokens": 300},
        }
        rag_resp_2 = {"evidences": [{"doc_id": "ND15-27", "text": "Khuyến cáo không phải là thuốc là hợp lệ."}]}
        llm_rag_2 = {
            "choices": [{"message": {"content": json.dumps({"pred_label": "COMPLIANT", "reason": "hợp lệ", "citations": [{"doc_id": "ND15-27", "quote": "không phải là thuốc"}]})}}],
            "usage": {"total_tokens": 260},
        }
        dual_rag = RagLLMRunner(mode="dual_rag", rag_url="http://127.0.0.1:8010/query", vllm_base_url="http://127.0.0.1:8000/v1", vllm_model="Qwen")
        with patch(
            "eval.runners.urlopen",
            side_effect=[
                _FakeHTTPResp(json.dumps(rag_resp_1).encode("utf-8")),
                _FakeHTTPResp(json.dumps(llm_rag_1).encode("utf-8")),
                _FakeHTTPResp(json.dumps(rag_resp_2).encode("utf-8")),
                _FakeHTTPResp(json.dumps(llm_rag_2).encode("utf-8")),
            ],
        ):
            rag_preds = dual_rag.predict_all(gold)

        class _StubTierA:
            def predict_batch(self, rows):
                t = rows[0]["claim_text"]
                if "Chữa khỏi" in t:
                    return [{"decision": "ESCALATE_TIER_B", "p_flag": 0.91, "threshold_tau": 0.1121, "latency_ms": 18.0}]
                return [{"decision": "COMPLIANT", "p_flag": 0.02, "threshold_tau": 0.1121, "latency_ms": 15.0}]

        guardrail_resp = {
            "pred_label": "PROHIBITED_MEDICAL_CLAIM",
            "reason": "Vi phạm NĐ 15",
            "retrieved_contexts": [{"doc_id": "ND15-27", "text": "Không quảng cáo như thuốc chữa bệnh."}],
            "citations": [{"doc_id": "ND15-27", "quote": "Không quảng cáo như thuốc chữa bệnh."}],
            "total_tokens": 220,
        }
        cascade = CascadeRunner(tier_a_classifier=_StubTierA(), guardrail_url="http://127.0.0.1:8020/predict")
        with patch("eval.runners.urlopen", return_value=_FakeHTTPResp(json.dumps(guardrail_resp).encode("utf-8"))):
            cascade_preds = cascade.predict_all(gold)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            res = evaluate_prediction_sets(
                gold_rows=gold,
                predictions_by_system={"single_llm": single_preds, "dual_rag": rag_preds, "cascade": cascade_preds},
                out_dir=out_dir,
            )
            by_name = {s["system"]: s for s in res["systems"]}
            self.assertEqual(by_name["cascade"]["binary_recall"], 1.0)
            self.assertEqual(by_name["cascade"]["tier_a_resolved_rate"], 0.5)
            self.assertEqual(by_name["cascade"]["total_tokens"], 220)
            self.assertGreater(by_name["cascade"]["gpu_token_savings_vs_single_llm_pct"], 40.0)
            self.assertEqual(by_name["dual_rag"]["citation_faithfulness"], 1.0)
            self.assertTrue((out_dir / "benchmark_table.md").is_file())
            self.assertTrue((out_dir / "error_analysis.md").is_file())

    def test_loads_real_pilot_test_split(self):
        test_path = REPO_ROOT / "data/pilot_100/splits_70_15_15/test.jsonl"
        if not test_path.is_file():
            self.skipTest("Pilot test split missing")
        rows = load_gold_claims(test_path)
        self.assertEqual(len(rows), 80)


if __name__ == "__main__":
    unittest.main()
