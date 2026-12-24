"""Unit tests for Stage 4 Hybrid RAG (T16/T17), Stage 5 Tier-B P-D-U (T20), Stage 6 Guardrail (T21), and T26 in-process eval."""

from __future__ import annotations

import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1].parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.rag.hybrid_retriever import HybridLegalRetriever  # noqa: E402
from ai.rag.kg_store import LegalKnowledgeGraph  # noqa: E402
from ai.stage5.tier_b_agent import TierBAgent  # noqa: E402
from ai.stage6.guardrail import build_prediction_event_v010, verify_and_guardrail  # noqa: E402
from eval.runners import CascadeRunner, RagLLMRunner  # noqa: E402


class _FakeHTTPResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class Stage4To6IntegrationTests(unittest.TestCase):
    def test_kg_triples_point_to_existing_law_chunks_and_dual_rag_retrieves_them(self):
        ret = HybridLegalRetriever()
        kg = LegalKnowledgeGraph()
        for t in kg.triples:
            for cid in t["cited_chunk_ids"]:
                self.assertIn(cid, ret.chunk_by_id, f"Triple {t['triple_id']} references missing chunk {cid}")

        res_single = ret.retrieve("Viên uống đặc trị khỏi hẳn đau dạ dày", mode="single_rag", product_scope="thuc_pham")
        res_dual = ret.retrieve("Viên uống đặc trị khỏi hẳn đau dạ dày", mode="dual_rag", product_scope="thuc_pham")

        self.assertGreaterEqual(len(res_single["evidences"]), 3)
        self.assertEqual(len(res_single["triples"]), 0)
        self.assertGreaterEqual(len(res_dual["triples"]), 1)
        dual_ids = {ev["doc_id"] for ev in res_dual["evidences"]}
        self.assertIn("nd-15-2018:d27:k2", dual_ids)

    def test_tier_b_pdu_guardrail_nfkc_downgrades_hallucination_to_nei_and_builds_v010_event(self):
        ret = HybridLegalRetriever()
        agent = TierBAgent(retriever=ret, vllm_base_url="http://127.0.0.1:8000/v1", vllm_model="Qwen")

        # 1) Valid verbatim NFKC quote from nd-15-2018:d27:k2 -> guardrail passes
        chunk_text = ret.chunk_by_id["nd-15-2018:d27:k2"]["index_text"]
        verbatim_quote = chunk_text.splitlines()[1][:60]
        good_resp = {
            "choices": [{
                "message": {
                    "content": json.dumps({
                        "decision_tree_branch": "YES_CLEAR_VIOLATION",
                        "prosecutor_argument": "Gán tác dụng đặc trị bệnh cho TPBVSK.",
                        "defender_argument": "Không có cơ sở hợp pháp.",
                        "pred_label": "PROHIBITED_MEDICAL_CLAIM",
                        "reason": "Vi phạm Nghị định 15/2018 Điều 27.",
                        "citations": [{"doc_id": "nd-15-2018:d27:k2", "quote": verbatim_quote}],
                    }, ensure_ascii=False)
                }
            }],
            "usage": {"total_tokens": 310},
        }
        row = {
            "post_id": "fb:99",
            "claim_id": "C1",
            "claim_source": "post_text",
            "platform": "facebookads",
            "product_category": "tieu_hoa",
            "claim_text": "Sản phẩm đặc trị dứt điểm viêm loét dạ dày.",
        }
        with patch("ai.stage5.tier_b_agent.urlopen", return_value=_FakeHTTPResp(json.dumps(good_resp).encode("utf-8"))):
            raw_b = agent.evaluate_claim(row)
        guarded_ok = verify_and_guardrail(raw_b)
        self.assertTrue(guarded_ok["guardrail_passed"])
        self.assertEqual(guarded_ok["pred_label"], "PROHIBITED_MEDICAL_CLAIM")

        # 2) Fabricated quote / wrong doc_id -> guardrail downgrades to NEI
        bad_resp = {
            "choices": [{
                "message": {
                    "content": json.dumps({
                        "decision_tree_branch": "YES_CLEAR_VIOLATION",
                        "prosecutor_argument": "Trích dẫn sai.",
                        "defender_argument": "Cần kiểm tra lại.",
                        "pred_label": "PROHIBITED_MEDICAL_CLAIM",
                        "reason": "Đoán điều luật.",
                        "citations": [{"doc_id": "nd-15-2018:d27:k2", "quote": "câu này hoàn toàn bịa đặt không có trong nghị định"}],
                    }, ensure_ascii=False)
                }
            }],
            "usage": {"total_tokens": 250},
        }
        with patch("ai.stage5.tier_b_agent.urlopen", return_value=_FakeHTTPResp(json.dumps(bad_resp).encode("utf-8"))):
            raw_bad = agent.evaluate_claim(row)
        guarded_bad = verify_and_guardrail(raw_bad)
        self.assertFalse(guarded_bad["guardrail_passed"])
        self.assertEqual(guarded_bad["pred_label"], "NEI")

        # 3) Build Prediction Event v0.1.0 -> strictly 3 unique check types
        ev = build_prediction_event_v010(
            post_id="fb:99",
            source_event_id="evt-99",
            replay_run_id="run-99",
            guarded_results=[guarded_ok],
            processing_time_ms=85.4,
        )
        self.assertEqual(ev["schema_version"], "0.1.0")
        self.assertEqual(ev["inference_status"], "SUCCESS")
        self.assertEqual([c["type"] for c in ev["checks"]], ["metadata_mismatch", "prohibited_claim", "exaggerated_claim"])
        self.assertEqual(ev["checks"][1]["status"], "FLAGGED")
        self.assertEqual(ev["checks"][1]["evidence"][0]["regulation_reference"], "nd-15-2018:d27:k2")

    def test_in_process_rag_and_cascade_runners(self):
        ret = HybridLegalRetriever()

        class _StubTierA:
            def predict_batch(self, rows):
                return [{"decision": "COMPLIANT", "p_flag": 0.03, "threshold_tau": 0.1121, "latency_ms": 14.0}]

        cascade = CascadeRunner(tier_a_classifier=_StubTierA(), in_process=True, local_retriever=ret)
        res = cascade.predict_one({
            "post_id": "tiki:1",
            "claim_id": "C1",
            "claim_text": "Thực phẩm này không phải là thuốc.",
        })
        self.assertEqual(res.pred_label, "COMPLIANT")
        self.assertFalse(res.escalated_to_tier_b)
        self.assertEqual(res.total_tokens, 0)

        rag_runner = RagLLMRunner(mode="dual_rag", local_retriever=ret, vllm_base_url="http://127.0.0.1:8000/v1", vllm_model="Qwen")
        rag_resp = {
            "choices": [{"message": {"content": json.dumps({"pred_label": "COMPLIANT", "reason": "hợp lệ", "citations": []})}}],
            "usage": {"total_tokens": 190},
        }
        with patch("eval.runners.urlopen", return_value=_FakeHTTPResp(json.dumps(rag_resp).encode("utf-8"))):
            r_out = rag_runner.predict_one({
                "post_id": "tiki:1",
                "claim_id": "C1",
                "platform": "tiki",
                "domain": "dietary_supplements",
                "claim_text": "Bổ sung Vitamin C hỗ trợ sức đề kháng.",
            })
        self.assertEqual(r_out.pred_label, "COMPLIANT")
        self.assertGreaterEqual(len(r_out.retrieved_contexts), 3)


if __name__ == "__main__":
    unittest.main()
