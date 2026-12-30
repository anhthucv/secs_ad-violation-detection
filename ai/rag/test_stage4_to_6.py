"""Unit tests for Stage 4 Hybrid RAG (T16/T17), Stage 5 Tier-B P-D-U (T20), Stage 6 Guardrail (T21), and T26 in-process eval."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import types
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

    def test_qdrant_dense_rrf_fusion_and_graceful_fallback(self):
        class _FakePoint:
            def __init__(self, chunk_id: str, score: float) -> None:
                self.payload = {"chunk_id": chunk_id}
                self.score = score

        class _FakeQdrantClient:
            def __init__(self, should_fail: bool = False) -> None:
                self.should_fail = should_fail

            def collection_exists(self, name: str) -> bool:
                return True

            def query_points(self, collection, query, limit, query_filter=None, with_payload=True):
                if self.should_fail:
                    raise RuntimeError("qdrant timeout")
                return types.SimpleNamespace(
                    points=[
                        _FakePoint("nd-15-2018:d27:k2", 0.92),
                        _FakePoint("luat-qc:d8:k9", 0.85),
                    ]
                )

        class _FakeEncoder:
            def encode(self, texts):
                return [[0.1, 0.2, 0.3] for _ in texts]

        fake_qdrant_mod = types.SimpleNamespace(
            models=types.SimpleNamespace(
                Filter=lambda must: {"must": must},
                FieldCondition=lambda key, match: {"key": key, "match": match},
                MatchAny=lambda any: {"any": any},
            )
        )
        with patch.dict(sys.modules, {"qdrant_client": fake_qdrant_mod}):
            ret = HybridLegalRetriever(qdrant_client=_FakeQdrantClient(), encoder=_FakeEncoder())
            res_dense = ret.retrieve("đau dạ dày", mode="dense_only", product_scope="thuc_pham", top_k=3)
            self.assertIn("dense", res_dense["channels_used"])
            self.assertEqual(res_dense["evidences"][0]["doc_id"], "nd-15-2018:d27:k2")

            res_dual = ret.retrieve("Viên uống đặc trị khỏi hẳn đau dạ dày", mode="dual_rag", product_scope="thuc_pham", top_k=5)
            self.assertEqual(set(res_dual["channels_used"]), {"bm25", "dense", "kg"})
            by_id = {ev["doc_id"]: ev for ev in res_dual["evidences"]}
            self.assertIn("nd-15-2018:d27:k2", by_id)
            self.assertIn("dense", by_id["nd-15-2018:d27:k2"]["source"])
            self.assertIn("kg", by_id["nd-15-2018:d27:k2"]["source"])

            # Graceful fallback when Qdrant raises an error
            ret_err = HybridLegalRetriever(qdrant_client=_FakeQdrantClient(should_fail=True), encoder=_FakeEncoder())
            res_fallback = ret_err.retrieve("Viên uống đặc trị khỏi hẳn đau dạ dày", mode="dual_rag", product_scope="thuc_pham")
            self.assertGreaterEqual(len(res_fallback["evidences"]), 3)
            self.assertNotIn("dense", res_fallback["channels_used"])
            self.assertIsNotNone(ret_err.qdrant_last_error)

    def test_fastapi_rag_service_and_eval_retrieval(self):
        from fastapi.testclient import TestClient
        from ai.rag.eval_retrieval import run_retrieval_eval
        from ai.rag.service import create_app

        ret = HybridLegalRetriever()
        client = TestClient(create_app(retriever=ret))

        health = client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertTrue(health.json()["ok"])
        self.assertEqual(health.json()["chunks"], 83)

        bad = client.post("/query", json={"claim": "   "})
        self.assertEqual(bad.status_code, 400)

        bad_mode = client.post("/query", json={"claim": "abc", "mode": "invalid_mode"})
        self.assertEqual(bad_mode.status_code, 400)

        ok = client.post(
            "/query",
            json={
                "claim": "Nano curcumin đặc trị viêm loét dạ dày",
                "product_category": "tieu_hoa",
                "mode": "dual_rag",
            },
        )
        self.assertEqual(ok.status_code, 200)
        body = ok.json()
        self.assertEqual(body["product_scope"], "thuc_pham")
        self.assertGreaterEqual(len(body["evidences"]), 3)
        self.assertGreaterEqual(len(body["triples"]), 1)
        self.assertIn("latency_ms", body)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "eval_out"
            rep = run_retrieval_eval(retriever=ret, out_dir=out_dir)
            self.assertEqual(rep["queries_count"], 16)
            self.assertTrue((out_dir / "rag_eval_report.json").is_file())
            md = (out_dir / "rag_eval_report.md").read_text(encoding="utf-8")
            self.assertIn("Retrieval Benchmark", md)
            self.assertIn("FastAPI `/query` Smoke Test", md)
            self.assertNotIn("PubMed", md)

    def test_stage6_guardrail_asr_mapping_fastapi_and_verify_suite(self):
        from fastapi.testclient import TestClient
        from ai.stage6.service import create_app
        from ai.stage6.verify_guardrail import run_suite_verification, validate_prediction_event_v010

        ev = build_prediction_event_v010(
            post_id="fb:asr",
            source_event_id="evt-1",
            replay_run_id="run-1",
            guarded_results=[
                {
                    "claim_source": "asr_text",
                    "claim_text": "Chữa khỏi hoàn toàn bệnh tiểu đường.",
                    "pred_label": "PROHIBITED_MEDICAL_CLAIM",
                    "reason": "Vi phạm.",
                    "verified_citations": [{"doc_id": "nd-15-2018:d27:k2", "quote": "q"}],
                }
            ],
        )
        self.assertEqual(validate_prediction_event_v010(ev), [])
        self.assertEqual(ev["checks"][1]["evidence"][0]["source"], "transcript_text")

        # FastAPI /predict must accept JSON body cleanly (no HTTP 422 regression)
        class _CleanTierA:
            def predict_batch(self, rows):
                return [{"decision": "COMPLIANT", "p_flag": 0.01, "threshold_tau": 0.055, "latency_ms": 5.0}]

        client = TestClient(create_app(tier_a_classifier=_CleanTierA()))
        h = client.get("/health")
        self.assertEqual(h.status_code, 200)
        self.assertTrue(h.json()["ok"])

        bad = client.post("/predict", json={"claim_text": "   "})
        self.assertEqual(bad.status_code, 400)

        ok = client.post("/predict", json={"post_id": "tiki:1", "claim_id": "C1", "claim_text": "Không phải là thuốc."})
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.json()["pred_label"], "COMPLIANT")
        self.assertEqual(validate_prediction_event_v010(ok.json()["prediction_event"]), [])

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "n4_suite"
            summary = run_suite_verification(out_dir=out_dir)
            self.assertEqual(summary["scenarios_passed"], 6)
            self.assertEqual(summary["contract_valid_count"], 6)
            self.assertEqual(summary["guardrail_passed_count"], 3)
            self.assertEqual(summary["guardrail_downgraded_to_nei"], 3)
            self.assertTrue((out_dir / "guardrail_audit_log.jsonl").is_file())
            self.assertTrue((out_dir / "guardrail_audit_summary.json").is_file())
            self.assertTrue((out_dir / "guardrail_audit_report.md").is_file())

    def test_tier_b_gemini_backend_and_remote_rag_url(self):
        ret = HybridLegalRetriever()
        chunk_text = ret.chunk_by_id["nd-15-2018:d27:k2"]["index_text"]
        verbatim_quote = chunk_text.splitlines()[1][:60]

        def _make_urlopen(quote_text: str):
            def _fake(req, timeout=60.0):
                if "127.0.0.1:8010/query" in req.full_url:
                    return _FakeHTTPResp(
                        json.dumps(
                            {
                                "evidences": [
                                    {
                                        "doc_id": "nd-15-2018:d27:k2",
                                        "citation": "NĐ 15/2018 Điều 27 khoản 2",
                                        "text": chunk_text,
                                        "source": "bm25+dense+kg",
                                    }
                                ],
                                "triples": [
                                    {
                                        "triple_id": "KG-01",
                                        "relation": "PROHIBITED_ACT_AS_MEDICINE",
                                        "rule_summary": "Cấm quảng cáo như thuốc.",
                                        "cited_chunk_ids": ["nd-15-2018:d27:k2"],
                                    }
                                ],
                            },
                            ensure_ascii=False,
                        ).encode("utf-8")
                    )
                self.assertIn("generateContent", req.full_url)
                return _FakeHTTPResp(
                    json.dumps(
                        {
                            "candidates": [
                                {
                                    "content": {
                                        "parts": [
                                            {
                                                "text": json.dumps(
                                                    {
                                                        "decision_tree_branch": "YES_CLEAR_VIOLATION",
                                                        "prosecutor_argument": "Gán tác dụng điều trị.",
                                                        "defender_argument": "Không có căn cứ.",
                                                        "pred_label": "PROHIBITED_MEDICAL_CLAIM",
                                                        "reason": "Vi phạm Điều 27.",
                                                        "citations": [{"doc_id": "nd-15-2018:d27:k2", "quote": quote_text}],
                                                    },
                                                    ensure_ascii=False,
                                                )
                                            }
                                        ]
                                    }
                                }
                            ],
                            "usageMetadata": {"totalTokenCount": 321},
                        },
                        ensure_ascii=False,
                    ).encode("utf-8")
                )

            return _fake

        self.assertEqual(
            TierBAgent(rag_url="http://127.0.0.1:18010", llm_backend="gemini").rag_url,
            "http://127.0.0.1:18010/query",
        )
        self.assertEqual(
            TierBAgent(rag_url="http://127.0.0.1:8010/query", llm_backend="gemini").rag_url,
            "http://127.0.0.1:8010/query",
        )

        agent = TierBAgent(
            rag_url="http://127.0.0.1:8010",
            llm_backend="gemini",
            gemini_model="gemini-2.5-flash",
            gemini_api_key="fake-key",
        )
        row = {"post_id": "fb:g1", "claim_id": "C1", "claim_text": "Đặc trị dạ dày", "product_category": "tieu_hoa"}
        with patch("ai.stage5.tier_b_agent.urlopen", side_effect=_make_urlopen(verbatim_quote)):
            raw_ok = agent.evaluate_claim(row)
        self.assertEqual(raw_ok["llm_backend"], "gemini")
        self.assertEqual(raw_ok["llm_model"], "gemini-2.5-flash")
        self.assertEqual(raw_ok["total_tokens"], 321)
        g_ok = verify_and_guardrail(raw_ok)
        self.assertTrue(g_ok["guardrail_passed"])
        self.assertEqual(g_ok["pred_label"], "PROHIBITED_MEDICAL_CLAIM")

        with patch("ai.stage5.tier_b_agent.urlopen", side_effect=_make_urlopen("trích dẫn bịa đặt không tồn tại")):
            raw_bad = agent.evaluate_claim(row)
        g_bad = verify_and_guardrail(raw_bad)
        self.assertFalse(g_bad["guardrail_passed"])
        self.assertEqual(g_bad["pred_label"], "NEI")


if __name__ == "__main__":
    unittest.main()
