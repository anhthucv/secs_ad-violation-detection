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

    def test_openai_compatible_url_normalization_and_response_format_fallback(self):
        from urllib.error import HTTPError
        from ai.stage5.tier_b_agent import _normalize_openai_chat_url

        self.assertEqual(
            _normalize_openai_chat_url("https://mkp-api.fptcloud.com"),
            "https://mkp-api.fptcloud.com/v1/chat/completions",
        )
        self.assertEqual(
            _normalize_openai_chat_url("http://127.0.0.1:8000/v1"),
            "http://127.0.0.1:8000/v1/chat/completions",
        )
        self.assertEqual(
            _normalize_openai_chat_url("https://dashscope-intl.aliyuncs.com/compatible-mode/v1"),
            "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions",
        )

        ret = HybridLegalRetriever()
        agent = TierBAgent(
            retriever=ret,
            llm_backend="openai",
            vllm_base_url="https://mkp-api.fptcloud.com",
            vllm_model="GLM-5.4",
            vllm_api_key="fake-key",
        )
        self.assertEqual(agent.max_tokens, 4096)
        self.assertEqual(agent.reasoning_effort, "low")

        seen_formats = []

        def _fake_urlopen(req, timeout=60.0):
            body = json.loads(req.data.decode("utf-8"))
            self.assertEqual(req.full_url, "https://mkp-api.fptcloud.com/v1/chat/completions")
            self.assertEqual(body["max_tokens"], 4096)
            self.assertEqual(body["reasoning_effort"], "low")
            fmt = body.get("response_format")
            seen_formats.append(fmt["type"] if isinstance(fmt, dict) else None)
            if fmt and fmt.get("type") == "json_schema":
                raise HTTPError(req.full_url, 400, "Bad Request", None, io.BytesIO(b"json_schema unsupported"))
            return _FakeHTTPResp(
                json.dumps(
                    {
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {
                                    "content": json.dumps(
                                        {
                                            "decision_tree_branch": "NO_COMPLIANT",
                                            "prosecutor_argument": "Không có vi phạm.",
                                            "defender_argument": "Hợp lệ.",
                                            "pred_label": "COMPLIANT",
                                            "reason": "Đạt yêu cầu.",
                                            "citations": [],
                                        },
                                        ensure_ascii=False,
                                    )
                                },
                            }
                        ],
                        "usage": {"total_tokens": 120},
                    },
                    ensure_ascii=False,
                ).encode("utf-8")
            )

        with patch("ai.stage5.tier_b_agent.urlopen", side_effect=_fake_urlopen):
            res = agent.evaluate_claim({"post_id": "fb:o1", "claim_id": "C1", "claim_text": "Sản phẩm chứa vitamin C."})
        self.assertEqual(seen_formats, ["json_schema", "json_object"])
        self.assertEqual(res["llm_backend"], "openai")
        self.assertEqual(res["llm_model"], "GLM-5.4")
        self.assertEqual(res["pred_label"], "COMPLIANT")
        self.assertEqual(res["total_tokens"], 120)

    def _behavior_agent(self, replies, calls, mode="behavior"):
        def _fake_urlopen(req, timeout=60.0):
            calls.append(json.loads(req.data.decode("utf-8")))
            body = {"choices": [{"message": {"content": json.dumps(replies[len(calls) - 1], ensure_ascii=False)}}], "usage": {"total_tokens": 100}}
            return _FakeHTTPResp(json.dumps(body).encode("utf-8"))

        with patch.dict("os.environ", {"TIER_B_RAG_MODE": mode}):
            agent = TierBAgent(retriever=HybridLegalRetriever(), llm_backend="openai", vllm_model="GLM-5.4")
        return agent, patch("ai.stage5.tier_b_agent.urlopen", side_effect=_fake_urlopen), patch(
            "ai.stage5.tier_b_agent._LOOPBACK_HOSTS", frozenset()
        )

    def test_behavior_mode_maps_behavior_and_product_type_to_fixed_laws(self):
        quote = "nêu ý kiến người bệnh mô tả thực phẩm có tác dụng điều trị bệnh"
        verdict = {"pred_label": "PROHIBITED_MEDICAL_CLAIM", "reason": "r", "citations": [{"doc_id": "nd-87-2026:d71:k4", "quote": quote}]}
        calls = []
        agent, p1, p2 = self._behavior_agent(
            [{"loai_san_pham": "thuc_pham", "dau_hieu": "khỏi", "hanh_vi": ["NGUOI_BENH_KE", "CHUA_BENH", "MA_LA"]}, verdict], calls
        )
        with p1, p2:
            res = verify_and_guardrail(agent.evaluate_claim({"claim_text": "Tôi đã khỏi bệnh nhờ trà này."}))
        self.assertEqual(
            [c["doc_id"] for c in res["retrieved_contexts"]],
            ["nd-15-2018:d27:k2", "nd-87-2026:d71:k4", "luat-duoc:d6:k15", "nd-87-2026:d69:k4:a"],
        )
        self.assertEqual(calls[0]["response_format"]["json_schema"]["name"], "ad_behavior")
        self.assertEqual(calls[1]["response_format"]["json_schema"]["name"], "pdu_verdict")
        self.assertIn("Tôi đã khỏi bệnh", calls[0]["messages"][1]["content"])
        self.assertTrue(res["guardrail_passed"])
        self.assertEqual((res["pred_label"], res["total_tokens"]), ("PROHIBITED_MEDICAL_CLAIM", 200))
        self.assertEqual(res["hanh_vi"], ["NGUOI_BENH_KE", "CHUA_BENH"])

    def test_behavior_mode_falls_back_to_dual_rag_without_a_known_behavior(self):
        for codes in (["KHONG_DAU_HIEU"], ["MA_LA"], None):
            calls = []
            agent, p1, p2 = self._behavior_agent(
                [{"loai_san_pham": "x", "hanh_vi": codes}, {"pred_label": "COMPLIANT", "citations": []}], calls
            )
            with p1, p2:
                res = agent.evaluate_claim({"claim_text": "Bổ sung vitamin C.", "product_category": "mien_dich"})
            self.assertGreaterEqual(len(res["retrieved_contexts"]), 3)
            self.assertEqual((res["kg_triples"], res["loai_san_pham"], res["pred_label"]), ([], "thuc_pham", "COMPLIANT"))

    def test_behavior_mode_uses_post_category_when_product_type_is_unknown(self):
        food, cosmetic, general = "nd-15-2018:d27:k2", "nd-342-2025:d4:k2", "luat-qc:d19:k1"
        for said, category, first_law in (
            ("khac", "tieu_hoa", food),
            ("khac", "lam_dep", cosmetic),
            ("khac", "than_kinh_giac_ngu", general),
            ("my_pham", "tieu_hoa", cosmetic),
        ):
            agent, p1, p2 = self._behavior_agent(
                [{"loai_san_pham": said, "hanh_vi": ["CHUA_BENH"]}, {"pred_label": "NEI", "citations": []}], []
            )
            with p1, p2:
                res = agent.evaluate_claim({"claim_text": "Trị dứt điểm.", "product_category": category})
            self.assertIn(first_law, [c["doc_id"] for c in res["retrieved_contexts"]])

    def test_qwen_lora_mode_asks_the_adapter_and_quotes_the_numbered_laws(self):
        hint = {"loai_san_pham": "thuc_pham", "hanh_vi": ["CHUA_BENH"]}
        for answer, label, laws in (
            ({"nhan": "NHU_THUOC", "dieu_luat": [1, 3, 3, 9]}, "PROHIBITED_MEDICAL_CLAIM", ["luat-duoc:d6:k15", "nd-15-2018:d27:k2"]),
            ({"nhan": "HOP_LE", "dieu_luat": [1]}, "COMPLIANT", []),
            ({"nhan": "THIEU_CAN_CU", "dieu_luat": []}, "NEI", []),
            ({"nhan": "NHU_THUOC", "dieu_luat": []}, "NEI", []),  # the guardrail rejects an uncited violation
            ({"nhan": "LA", "dieu_luat": None}, "NEI", []),
        ):
            calls = []
            agent, p1, p2 = self._behavior_agent([hint, answer], calls, "qwen_lora")
            with p1, p2:
                res = verify_and_guardrail(agent.evaluate_claim({"claim_text": "Trà trị tiểu đường."}))
            self.assertEqual([c["model"] for c in calls], ["GLM-5.4", "tier-b-lora"])
            self.assertIn("[1] Luật Dược", calls[1]["messages"][1]["content"])
            self.assertEqual((res["pred_label"], res["llm_model"]), (label, "tier-b-lora"))
            self.assertEqual([c["doc_id"] for c in res["verified_citations"]], laws)

    def test_min_interval_spaces_every_llm_request(self):
        now, sent = [100.0], []
        replies = [{"loai_san_pham": "thuc_pham", "hanh_vi": ["CHUA_BENH"]}, {"pred_label": "NEI", "citations": []}] * 2
        with patch.dict("os.environ", {"TIER_B_MIN_INTERVAL_S": "13"}), patch(
            "ai.stage5.tier_b_agent.time.monotonic", side_effect=lambda: now[0]
        ), patch("ai.stage5.tier_b_agent.time.sleep", side_effect=lambda s: now.__setitem__(0, now[0] + s)):
            agent, p1, p2 = self._behavior_agent(replies, [])
            with p1 as opened, p2:
                fake = opened.side_effect
                opened.side_effect = lambda *a, **k: (sent.append(now[0]), fake(*a, **k))[1]
                for _ in range(2):
                    agent.evaluate_claim({"claim_text": "Trị dứt điểm."})
        self.assertEqual(sent, [113.0, 126.0, 139.0, 152.0])

    def test_rag_mode_default_is_unchanged_and_bad_values_are_rejected(self):
        ret = HybridLegalRetriever()
        with patch.dict("os.environ", {"TIER_B_RAG_MODE": ""}):
            self.assertEqual(TierBAgent(retriever=ret).rag_mode, "dual_rag")
        with patch.dict("os.environ", {"TIER_B_RAG_MODE": "sai"}), self.assertRaises(ValueError):
            TierBAgent(retriever=ret)
        with patch.dict("os.environ", {"TIER_B_RAG_MODE": "behavior"}), self.assertRaises(ValueError):
            TierBAgent(retriever=ret, llm_backend="gemini")


if __name__ == "__main__":
    unittest.main()
