"""Unit and integration tests for the E2E pipeline bridge (`ai/e2e_pipeline.py` + `POST /predict-post`)."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.e2e_pipeline import (  # noqa: E402
    compute_overall_triage_status,
    export_candidates_from_parquet,
    extract_stage3_post_from_spark_row,
    make_event_id,
    run_e2e_pipeline,
    score_and_push_claims,
)
from ai.stage3.tasks import decompose_claims_sync  # noqa: E402

try:
    import pyarrow  # type: ignore[import-not-found]
    import pyarrow.parquet  # type: ignore[import-not-found]

    HAS_PYARROW = True
except ImportError:
    HAS_PYARROW = False

try:
    import jsonschema  # type: ignore[import-not-found]

    HAS_JSONSCHEMA = True
except ImportError:
    HAS_JSONSCHEMA = False

try:
    from fastapi.testclient import TestClient

    HAS_TESTCLIENT = True
except ImportError:
    HAS_TESTCLIENT = False


def _assert_prediction_event_v010(tc: unittest.TestCase, event: dict[str, Any]) -> None:
    """Validate against contracts/prediction-event.schema.json (plus PredictionContractValidator rules)."""
    schema_path = REPO_ROOT / "contracts/prediction-event.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    if HAS_JSONSCHEMA:
        jsonschema.validate(instance=event, schema=schema)

    allowed_top = {
        "schema_version",
        "event_id",
        "source_event_id",
        "post_id",
        "replay_run_id",
        "inference_status",
        "model_version",
        "processed_at",
        "processing_time_ms",
        "error",
        "checks",
    }
    tc.assertTrue(set(event.keys()) <= allowed_top)
    tc.assertEqual(event["schema_version"], "0.1.0")
    tc.assertTrue(event["event_id"])
    tc.assertTrue(event["source_event_id"])
    tc.assertTrue(event["post_id"])
    tc.assertTrue(event["replay_run_id"])
    tc.assertEqual(event["inference_status"], "SUCCESS")
    tc.assertNotIn("error", event)
    tc.assertTrue(str(event["processed_at"]).endswith("Z"))

    checks = event["checks"]
    tc.assertEqual(len(checks), 3)
    types = [c["type"] for c in checks]
    tc.assertEqual(set(types), {"metadata_mismatch", "prohibited_claim", "exaggerated_claim"})
    valid_sources = {"post_text", "ocr_text", "transcript_text", "metadata", "external_reference"}
    for chk in checks:
        tc.assertIn(chk["status"], {"FLAGGED", "NOT_FLAGGED", "INDETERMINATE"})
        tc.assertIsInstance(chk["evidence"], list)
        for ev in chk["evidence"]:
            tc.assertIn(ev["source"], valid_sources)
            tc.assertTrue(ev["text"])


class _MockBackendServer:
    """In-memory Spring Boot `/api/v1/predictions` mock supporting idempotent POST & GET."""

    def __init__(self) -> None:
        self.store: dict[str, dict[str, Any]] = {}
        self.post_calls: list[tuple[str, int]] = []
        store = self.store
        calls = self.post_calls

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                if self.path != "/api/v1/predictions":
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                eid = str(body["event_id"])
                created = eid not in store
                if created:
                    store[eid] = body
                status = 201 if created else 200
                calls.append((eid, status))
                resp = json.dumps({"event_id": eid, "post_id": body["post_id"]}, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def do_GET(self) -> None:  # noqa: N802
                prefix = "/api/v1/predictions/"
                if not self.path.startswith(prefix):
                    self.send_response(404)
                    self.end_headers()
                    return
                eid = unquote(self.path[len(prefix):])
                if eid not in store:
                    self.send_response(404)
                    self.end_headers()
                    return
                resp = json.dumps(store[eid], ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        host, port = self.server.server_address
        self.base_url = f"http://{host}:{port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> _MockBackendServer:
        self.thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


class _StubTierA:
    def predict_batch(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for r in rows:
            txt = r["claim_text"].lower()
            if "chứa vitamin c" in txt:
                out.append({"decision": "COMPLIANT", "p_flag": 0.01})
            else:
                out.append({"decision": "FLAGGED_OR_NEI", "p_flag": 0.91})
        return out


class _StubTierB:
    llm_backend = "stub"
    active_model_name = "stub-model"
    retriever = None

    def evaluate_claim(self, row: dict[str, Any]) -> dict[str, Any]:
        txt = row["claim_text"].lower()
        doc_text = "Nghiêm cấm quảng cáo thực phẩm bảo vệ sức khỏe như thuốc chữa bệnh theo Luật Quảng cáo."
        if "chữa khỏi ung thư" in txt:
            return {
                **row,
                "pred_label": "PROHIBITED_CLAIM",
                "reason": "Tuyên bố chữa khỏi bệnh ung thư.",
                "citations": [{"doc_id": "LAW-01", "quote": "thuốc chữa bệnh"}],
                "retrieved_contexts": [{"doc_id": "LAW-01", "text": doc_text}],
                "total_tokens": 42,
            }
        if "bịa trích dẫn" in txt:
            return {
                **row,
                "pred_label": "EXAGGERATED_ABSOLUTE_CLAIM",
                "reason": "Trích dẫn ảo để kiểm tra guardrail.",
                "citations": [{"doc_id": "LAW-FAKE", "quote": "không tồn tại trong KB"}],
                "retrieved_contexts": [{"doc_id": "LAW-01", "text": doc_text}],
                "total_tokens": 30,
            }
        return {
            **row,
            "pred_label": "EXAGGERATED_ABSOLUTE_CLAIM",
            "reason": "Phóng đại hiệu quả 100%.",
            "citations": [{"doc_id": "LAW-01", "quote": "quảng cáo thực phẩm bảo vệ sức khỏe"}],
            "retrieved_contexts": [{"doc_id": "LAW-01", "text": doc_text}],
            "total_tokens": 25,
        }


class E2EPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dict_path = REPO_ROOT / "streaming/dictionaries/dictionary-v1.json"

    def test_stage3_preserves_trace_ids_only_when_present(self) -> None:
        base_post = {"post_id": "p-no-trace", "post_text": "Sản phẩm cam kết chữa khỏi 100%."}
        out_plain = decompose_claims_sync(base_post, dictionary_path=self.dict_path, backend="rule")
        self.assertNotIn("source_event_id", out_plain)
        self.assertNotIn("replay_run_id", out_plain)

        traced_post = {
            "post_id": "p-trace",
            "event_id": "evt-0001",
            "replay_run_id": "run-0009",
            "post_text": "Sản phẩm cam kết chữa khỏi 100%.",
        }
        out_traced = decompose_claims_sync(traced_post, dictionary_path=self.dict_path, backend="rule")
        self.assertEqual(out_traced["source_event_id"], "evt-0001")
        self.assertEqual(out_traced["replay_run_id"], "run-0009")

    def test_export_candidates_flattens_filters_and_deduplicates(self) -> None:
        raw_evt_p2 = json.dumps(
            {
                "schema_version": "0.2.0",
                "event_id": "evt-p2",
                "replay_run_id": "run-1",
                "post_id": "post-2",
                "post_text": "Viên uống cam kết khỏi hẳn sau 7 ngày",
                "content_type": "text_image",
                "media_items": [{"type": "image", "path": "s3://posts-media/p2.jpg"}],
                "platform": "tiki",
            },
            ensure_ascii=False,
        ).encode("utf-8")

        rows = [
            # Invalid record must be skipped
            {"status": "invalid", "route": "invalid", "event": {"post_id": "bad-1", "post_text": "x"}},
            # Non-candidate route must be skipped
            {"status": "valid", "route": "not_candidate", "event": {"post_id": "clean-1", "post_text": "x"}},
            # Older Kafka offset for post-1
            {
                "status": "valid",
                "route": "candidate",
                "topic": "posts.raw",
                "partition": 0,
                "offset": 10,
                "candidate_reason": "configured_phrase_match",
                "event": {
                    "event_id": "evt-p1-old",
                    "replay_run_id": "run-1",
                    "post_id": "post-1",
                    "post_text": "Bản cũ",
                    "content_type": "text",
                    "media_items": [],
                },
            },
            # Newer Kafka offset for post-1 (must win deduplication)
            {
                "status": "valid",
                "route": "candidate",
                "topic": "posts.raw",
                "partition": 0,
                "offset": 25,
                "candidate_reason": "configured_phrase_match",
                "candidate_rule_version": "v1",
                "event": {
                    "event_id": "evt-p1-new",
                    "replay_run_id": "run-1",
                    "post_id": "post-1",
                    "post_text": "Bản mới chữa khỏi tiểu đường",
                    "content_type": "text",
                    "media_items": [],
                    "platform": "facebook",
                },
            },
            # Fallback to raw_value JSON bytes when `event` struct is absent
            {
                "status": "valid",
                "route": "candidate",
                "topic": "posts.raw",
                "partition": 0,
                "offset": 30,
                "raw_value": raw_evt_p2,
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            out_jsonl = Path(tmp) / "candidates.jsonl"
            summary = export_candidates_from_parquet(
                parquet_input="memory://test",
                out_jsonl=out_jsonl,
                routes="candidate",
                rows_override=rows,
            )
            self.assertEqual(summary["posts_exported"], 2)
            self.assertEqual(summary["duplicates_collapsed"], 1)
            self.assertEqual(summary["skipped_status"], 1)
            self.assertEqual(summary["skipped_route"], 1)

            exported = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
            by_id = {p["post_id"]: p for p in exported}
            self.assertEqual(by_id["post-1"]["source_event_id"], "evt-p1-new")
            self.assertEqual(by_id["post-1"]["post_text"], "Bản mới chữa khỏi tiểu đường")
            self.assertEqual(by_id["post-1"]["kafka_offset"], 25)
            self.assertEqual(by_id["post-2"]["source_event_id"], "evt-p2")
            self.assertEqual(by_id["post-2"]["media_items"], [{"type": "image", "path": "s3://posts-media/p2.jpg"}])

        # Also cover direct extract helper with missing post_id
        self.assertIsNone(extract_stage3_post_from_spark_row({"event": {"post_text": "no id"}}))

    @unittest.skipUnless(HAS_PYARROW, "pyarrow not installed in local Python")
    def test_export_candidates_reads_real_hive_partitioned_parquet(self) -> None:
        import pyarrow as pa  # type: ignore[import-not-found]
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        with tempfile.TemporaryDirectory() as tmp:
            pq_dir = Path(tmp) / "spark_out" / "route=candidate"
            pq_dir.mkdir(parents=True)
            table = pa.table(
                {
                    "status": ["valid"],
                    "candidate_reason": ["configured_phrase_match"],
                    "event": [
                        {
                            "event_id": "evt-pq-1",
                            "replay_run_id": "run-pq",
                            "post_id": "post-pq-1",
                            "post_text": "Cam kết chữa khỏi 100%",
                            "content_type": "text",
                            "media_items": [],
                        }
                    ],
                }
            )
            pq.write_table(table, pq_dir / "part-000.parquet")
            out_jsonl = Path(tmp) / "out.jsonl"
            summary = export_candidates_from_parquet(parquet_input=str(Path(tmp) / "spark_out"), out_jsonl=out_jsonl)
            self.assertEqual(summary["posts_exported"], 1)
            rec = json.loads(out_jsonl.read_text(encoding="utf-8").strip())
            self.assertEqual(rec["spark_route"], "candidate")
            self.assertEqual(rec["post_id"], "post-pq-1")

    def test_score_and_push_claims_contract_guardrail_and_backend_idempotency(self) -> None:
        claims_rows = [
            {
                "post_id": "post-flagged",
                "source_event_id": "evt-flagged",
                "replay_run_id": "run-test",
                "claims": [
                    {"claim_id": "C1", "claim_text": "Sản phẩm chứa vitamin C tự nhiên.", "claim_source": "post_text"},
                    {"claim_id": "C2", "claim_text": "Chữa khỏi ung thư sau 7 ngày.", "claim_source": "asr_text"},
                    {"claim_id": "C3", "claim_text": "Câu bịa trích dẫn không tồn tại.", "claim_source": "ocr_text"},
                ],
            },
            {
                "post_id": "post-empty",
                "source_event_id": "evt-empty",
                "replay_run_id": "run-test",
                "claims": [],
            },
        ]

        with tempfile.TemporaryDirectory() as tmp, _MockBackendServer() as backend:
            claims_path = Path(tmp) / "claims.jsonl"
            out_path = Path(tmp) / "preds.jsonl"
            claims_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in claims_rows) + "\n",
                encoding="utf-8",
            )

            summary = score_and_push_claims(
                claims_jsonl=claims_path,
                out_jsonl=out_path,
                tier_a_classifier=_StubTierA(),
                tier_b_agent=_StubTierB(),
                backend_url=backend.base_url,
                verify_db=True,
                replay_run_id="run-test",
            )
            self.assertEqual(summary["posts_processed"], 2)
            self.assertEqual(summary["tier_a_cleared_count"], 1)
            self.assertEqual(summary["tier_b_escalated_count"], 2)
            self.assertEqual(summary["guardrail_downgraded_count"], 1)
            self.assertEqual(summary["backend_pushed_count"], 2)
            self.assertEqual(summary["backend_verified_count"], 2)
            self.assertEqual(summary["backend_failed_count"], 0)

            preds = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
            by_post = {p["post_id"]: p for p in preds}

            ev_flagged = by_post["post-flagged"]["prediction_event"]
            _assert_prediction_event_v010(self, ev_flagged)
            self.assertEqual(compute_overall_triage_status(ev_flagged), "FLAGGED")
            prohibited_chk = next(c for c in ev_flagged["checks"] if c["type"] == "prohibited_claim")
            self.assertEqual(prohibited_chk["status"], "FLAGGED")
            sources = {e["source"] for e in prohibited_chk["evidence"]}
            self.assertEqual(sources, {"transcript_text"})  # asr_text mapped to transcript_text
            c3 = next(r for r in by_post["post-flagged"]["claim_results"] if r["claim_id"] == "C3")
            self.assertEqual(c3["pred_label"], "NEI")
            self.assertFalse(c3["guardrail_passed"])
            self.assertEqual(c3["original_pred_label"], "EXAGGERATED_ABSOLUTE_CLAIM")

            ev_empty = by_post["post-empty"]["prediction_event"]
            _assert_prediction_event_v010(self, ev_empty)
            self.assertEqual(compute_overall_triage_status(ev_empty), "NOT_FLAGGED")

            # Idempotent replay (200 OK instead of 201 Created)
            out_replay = Path(tmp) / "preds_replay.jsonl"
            replay_summary = score_and_push_claims(
                claims_jsonl=claims_path,
                out_jsonl=out_replay,
                tier_a_classifier=_StubTierA(),
                tier_b_agent=_StubTierB(),
                backend_url=backend.base_url,
                verify_db=True,
                replay_run_id="run-test",
            )
            self.assertEqual(replay_summary["backend_pushed_count"], 2)
            expected_id = make_event_id("run-test", "post-flagged")
            statuses_for_post = [st for eid, st in backend.post_calls if eid == expected_id]
            self.assertEqual(statuses_for_post, [201, 200])

    def test_full_run_e2e_traces_same_post_id_across_all_stages(self) -> None:
        posts = [
            {
                "post_id": "fb-trace-001",
                "event_id": "evt-fb-trace-001",
                "replay_run_id": "run-trace-2026",
                "platform": "facebook",
                "post_text": "Sản phẩm cam kết chữa khỏi ung thư 100% chỉ sau 7 ngày, hoàn tiền nếu không khỏi.",
                "content_type": "text",
                "media_items": [],
            }
        ]
        with tempfile.TemporaryDirectory() as tmp, _MockBackendServer() as backend:
            posts_path = Path(tmp) / "posts.jsonl"
            work_dir = Path(tmp) / "work"
            posts_path.write_text(
                "\n".join(json.dumps(p, ensure_ascii=False) for p in posts) + "\n",
                encoding="utf-8",
            )

            trace = run_e2e_pipeline(
                work_dir=work_dir,
                posts_jsonl=posts_path,
                stage3_backend="rule",
                dictionary_path=self.dict_path,
                tier_a_classifier=_StubTierA(),
                tier_b_agent=_StubTierB(),
                backend_url=backend.base_url,
                verify_db=True,
                replay_run_id="run-trace-2026",
            )
            self.assertEqual(trace["counts"]["stage3_processed"], 1)
            self.assertEqual(trace["counts"]["predictions_built"], 1)
            self.assertEqual(trace["counts"]["backend_pushed"], 1)
            self.assertEqual(trace["counts"]["backend_verified"], 1)

            self.assertEqual(trace["post_ids"]["spark_candidates"], ["fb-trace-001"])
            self.assertEqual(trace["post_ids"]["predictions_built"], ["fb-trace-001"])
            self.assertEqual(trace["post_ids"]["backend_pushed"], ["fb-trace-001"])
            self.assertEqual(trace["post_ids"]["backend_verified"], ["fb-trace-001"])

            claims_line = json.loads((work_dir / "02_stage3_claims.jsonl").read_text(encoding="utf-8").strip())
            pred_line = json.loads((work_dir / "03_predictions.jsonl").read_text(encoding="utf-8").strip())
            self.assertEqual(claims_line["post_id"], "fb-trace-001")
            self.assertEqual(claims_line["source_event_id"], "evt-fb-trace-001")
            self.assertEqual(pred_line["post_id"], "fb-trace-001")
            self.assertEqual(pred_line["source_event_id"], "evt-fb-trace-001")
            self.assertIn(pred_line["event_id"], backend.store)
            _assert_prediction_event_v010(self, backend.store[pred_line["event_id"]])

    @unittest.skipUnless(HAS_TESTCLIENT, "FastAPI TestClient not available")
    def test_stage6_predict_post_endpoint_and_backend_forwarding(self) -> None:
        from ai.stage6.service import create_app

        app = create_app(tier_a_classifier=_StubTierA(), tier_b_agent=_StubTierB())
        client = TestClient(app)

        with _MockBackendServer() as backend:
            resp = client.post(
                "/predict-post",
                json={
                    "post_id": "post-api-1",
                    "source_event_id": "evt-api-1",
                    "replay_run_id": "run-api",
                    "event_id": "pred-run-api-post-api-1",
                    "backend_url": backend.base_url,
                    "claims": [
                        {"claim_id": "C1", "claim_text": "Chứa vitamin C", "claim_source": "post_text"},
                        {"claim_id": "C2", "claim_text": "Chữa khỏi ung thư", "claim_source": "ocr_text"},
                    ],
                },
            )
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["claim_count"], 2)
            self.assertEqual(body["backend_http_status"], 201)
            self.assertIsNone(body["backend_error"])
            _assert_prediction_event_v010(self, body["prediction_event"])
            self.assertIn("pred-run-api-post-api-1", backend.store)

            # Empty claims post also succeeds and emits valid v0.1.0 event
            resp_empty = client.post(
                "/predict-post",
                json={
                    "post_id": "post-api-empty",
                    "source_event_id": "evt-api-empty",
                    "replay_run_id": "run-api",
                    "claims": [],
                },
            )
            self.assertEqual(resp_empty.status_code, 200)
            _assert_prediction_event_v010(self, resp_empty.json()["prediction_event"])


if __name__ == "__main__":
    unittest.main()
