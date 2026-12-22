import csv
import io
import json
import os
import tempfile
import unittest
from http.client import IncompleteRead
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError
from uuid import uuid4

from . import __main__ as cli
from . import http, law, neo4j_loader, substance


class LegalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.rows = law.read_chunks(cli.mock_source(), mock=True)
        self.identifier, self.row = next(iter(self.rows.items()))
        self.state = {"chunks": {}, "retired": []}
        self.export = self.path / "review.csv"

    def sync(self, rows=None, client=cli.mock_extract, **options):
        rows = self.rows if rows is None else rows
        return law.extract_chunks(rows, law.quarantine(rows), self.state, lambda: None, client, **options)

    def edit_csv(self, **changes):
        with self.export.open(encoding="utf-8-sig", newline="") as source:
            records = list(csv.DictReader(source))
        records[0].update(changes)
        with self.export.open("w", encoding="utf-8-sig", newline="") as target:
            writer = csv.DictWriter(target, law.REVIEW_COLUMNS)
            writer.writeheader()
            writer.writerows(records)

    def entries(self):
        return law.current_entries(self.rows, self.state)

    def test_current_corpus_and_quarantine(self):
        issues = law.quarantine(law.read_chunks(law.LAW_PATH))
        # Stable detector examples use fixtures so the suite survives a T15 fix.
        for number, body in [(3, "Quảng cáo."), (10, "Quảng cáo."), (13, "(được bãi bỏ).")]:
            row = {**self.row, "text": f"Khoản trước. {number}.{body}"}
            self.assertIn(self.identifier, law.quarantine({self.identifier: row}))
        self.assertFalse(law.quarantine({self.identifier: {**self.row, "text": "Phạt 50.000.000 đồng."}}))
        self.assertTrue(all(reasons for reasons in issues.values()))

    def test_source_validation_and_mock_kind(self):
        with self.assertRaisesRegex(ValueError, "incompatible"):
            law.read_chunks(cli.mock_source())
        malformed = self.path / "malformed.jsonl"
        malformed.write_text(cli.mock_source().read_text() * 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            law.read_chunks(malformed, mock=True)
        malformed.write_text("\n")
        with self.assertRaisesRegex(ValueError, "empty"):
            law.read_chunks(malformed, mock=True)

    def test_extraction_payload(self):
        with self.assertRaises(ValueError):
            law.parse_completion("{", self.row)
        with self.assertRaises(ValueError):
            law.parse_completion('{"triples":[{}]}', self.row)
        self.assertEqual(law.parse_completion('{"triples":[]}', self.row), [])
        original = json.loads(cli.mock_extract(self.row))["triples"][0]
        with self.assertRaisesRegex(ValueError, "absent"):
            law.validate_triple({**original, "quote": "invented"}, self.row)
        with self.assertRaisesRegex(ValueError, "within evidence"):
            law.validate_triple({**original, "exception": "invented"}, self.row)
        with self.assertRaises(ValueError):
            law.validate_triple({**original, "chunk_id": "invented"}, self.row)
        self.assertEqual(law.parse_completion(json.dumps({"triples": [original, original]}), self.row), [original])

    def test_vllm_request(self):
        with patch.dict(os.environ, {"VLLM_BASE_URL": "http://fixture.invalid/v1", "VLLM_MODEL": "fixture",
                                     "VLLM_LEGAL_MAX_TOKENS": "4096", "VLLM_TIMEOUT": "1",
                                     "VLLM_MAX_MODEL_LEN": ""}):
            response = {"choices": [{"finish_reason": "stop",
                                    "message": {"content": cli.mock_extract(self.row)}}]}
            with patch.object(law, "fetch_json", side_effect=[{"data": [{"id": "fixture"}]}, response]) as fetch:
                self.assertEqual(law.vllm_client()(self.row), cli.mock_extract(self.row))
                request = fetch.call_args.args[0]
                self.assertTrue(request.full_url.endswith("/v1/chat/completions"))
                payload = json.loads(request.data)
                self.assertEqual(payload["response_format"]["type"], "json_schema")
                self.assertEqual(json.loads(payload["messages"][1]["content"]),
                                 {key: self.row[key] for key in law.LEGAL_INPUT_FIELDS})

    def test_duplicate_json_keys_cannot_hide_invalid_proposals(self):
        for content in ('{"triples":null,"triples":[]}',
                        '{"triples":[{"quote":"first","quote":"second"}]}'):
            with self.subTest(content=content), self.assertRaisesRegex(ValueError, "duplicate key"):
                law.parse_completion(content, self.row)
        with self.assertRaisesRegex(ValueError, r"validate triples\[1\]"):
            valid = json.loads(cli.mock_extract(self.row))["triples"][0]
            law.parse_completion(json.dumps({"triples": [valid, {**valid, "quote": "invalid"}]}), self.row)

    def test_vllm_length_retry_and_cap(self):
        row = law.read_chunks(law.LAW_PATH)["luat-qc:d23:k2"]
        models = {"data": [{"id": "fixture"}]}
        truncated = {"choices": [{"finish_reason": "length", "message": {"content": '{"triples":['}}]}
        complete = {"choices": [{"finish_reason": "stop", "message": {"content": '{"triples":[]}'}}]}
        with patch.dict(os.environ, {"VLLM_BASE_URL": "http://fixture.invalid/v1", "VLLM_MODEL": "fixture",
                                     "VLLM_LEGAL_MAX_TOKENS": "4096", "VLLM_TIMEOUT": "1",
                                     "VLLM_MAX_MODEL_LEN": ""}):
            with patch.object(law, "fetch_json", side_effect=[models, truncated, complete]) as fetch:
                self.assertEqual(law.parse_completion(law.vllm_client()(row), row), [])
                requests = [json.loads(call.args[0].data) for call in fetch.call_args_list[1:]]
                self.assertEqual([request["max_tokens"] for request in requests], [1024, 2048])
                self.assertEqual(requests[0]["messages"], requests[1]["messages"])
            with patch.object(law, "fetch_json", side_effect=[models, truncated, truncated, truncated]) as fetch:
                with self.assertRaisesRegex(ValueError, "finish_reason='length', max_tokens=4096"):
                    law.vllm_client()(row)
                self.assertEqual(fetch.call_count, 4)
            for response, diagnostic in (({"choices": []}, "missing choice"),
                                         ({"choices": [{"finish_reason": "content_filter"}]}, "content_filter"),
                                         ({"choices": [{"finish_reason": "stop", "message": {"content": None}}]},
                                          "empty or non-text")):
                with self.subTest(response=response), patch.object(law, "fetch_json", side_effect=[models, response]):
                    with self.assertRaisesRegex(ValueError, diagnostic):
                        law.vllm_client()(row)

    def test_vllm_length_retry_respects_context_budget(self):
        row = law.read_chunks(law.LAW_PATH)["luat-qc:d23:k2"]
        truncated = {"choices": [{"finish_reason": "length", "message": {"content": '{"triples":['}}],
                     "usage": {"prompt_tokens": 2500}}
        complete = {"choices": [{"finish_reason": "stop", "message": {"content": '{"triples":[]}'}}]}
        # Stage 3's server script defaults to a total context of 4096 tokens.
        for model_info, configured_limit in (({"id": "fixture", "max_model_len": 4096}, "8192"),
                                             ({"id": "fixture"}, "4096")):
            with self.subTest(model_info=model_info), patch.dict(os.environ, {
                "VLLM_BASE_URL": "http://fixture.invalid/v1", "VLLM_MODEL": "fixture", "VLLM_TIMEOUT": "1",
                "VLLM_LEGAL_MAX_TOKENS": "4096", "VLLM_MAX_MODEL_LEN": configured_limit,
            }):
                models = {"data": [model_info]}
                with patch.object(law, "fetch_json", side_effect=[models, truncated, complete]) as fetch:
                    self.assertEqual(law.vllm_client()(row), '{"triples":[]}')
                    requests = [json.loads(call.args[0].data) for call in fetch.call_args_list[1:]]
                    self.assertEqual([request["max_tokens"] for request in requests], [1024, 1596])
                with patch.object(law, "fetch_json", side_effect=[models, truncated, truncated]) as fetch:
                    with self.assertRaisesRegex(ValueError, "context_limit=4096, prompt_tokens=2500"):
                        law.vllm_client()(row)
                    self.assertEqual(fetch.call_count, 3)

    def test_vllm_truncated_http_body_and_error_detail(self):
        models = b'{"data":[{"id":"fixture"}]}'
        complete = b'{"choices":[{"finish_reason":"stop","message":{"content":"{\\"triples\\":[]}"}}]}'
        with patch.dict(os.environ, {"VLLM_BASE_URL": "http://fixture.invalid/v1", "VLLM_MODEL": "fixture",
                                     "VLLM_LEGAL_MAX_TOKENS": "1024", "VLLM_TIMEOUT": "1",
                                     "VLLM_MAX_MODEL_LEN": ""}):
            with patch.object(http, "urlopen", side_effect=[io.BytesIO(models), IncompleteRead(b"{", 5),
                                                           io.BytesIO(complete)]) as fetch:
                with patch.object(http.time, "sleep") as wait:
                    self.assertEqual(law.vllm_client()(self.row), '{"triples":[]}')
                    self.assertEqual(fetch.call_count, 3)
                    wait.assert_called_once_with(1)
            with patch.object(http, "urlopen", side_effect=[io.BytesIO(models), *[IncompleteRead(b"{", 5)] * 3]):
                with patch.object(http.time, "sleep"), self.assertRaisesRegex(RuntimeError, "body truncated"):
                    law.vllm_client()(self.row)
            with patch.object(http, "urlopen", side_effect=[io.BytesIO(models), TimeoutError(),
                                                           io.BytesIO(complete)]) as fetch:
                with patch.object(http.time, "sleep") as wait:
                    self.assertEqual(law.vllm_client()(self.row), '{"triples":[]}')
                    self.assertEqual([call.kwargs["timeout"] for call in fetch.call_args_list], [1, 1, 1])
                    wait.assert_called_once_with(1)
            for failure, diagnostic in ((TimeoutError("read timed out"), "TimeoutError: read timed out"),
                                        (URLError(ConnectionRefusedError("refused")), "ConnectionRefusedError: refused")):
                with self.subTest(failure=failure), patch.object(
                    http, "urlopen", side_effect=[io.BytesIO(models), failure, failure, failure]
                ) as fetch, patch.object(http.time, "sleep"):
                    with self.assertRaisesRegex(RuntimeError, diagnostic):
                        law.vllm_client()(self.row)
                    self.assertEqual(fetch.call_count, 4)
            error = HTTPError("http://fixture.invalid", 400, "bad request", {},
                              io.BytesIO(b'{"error":{"message":"maximum context length exceeded"}}'))
            with patch.object(http, "urlopen", side_effect=[io.BytesIO(models), error]) as fetch:
                with self.assertRaisesRegex(RuntimeError, "HTTP 400: maximum context length exceeded"):
                    law.vllm_client()(self.row)
                self.assertEqual(fetch.call_count, 2)

    def test_real_source_conditions_and_exceptions_are_verbatim(self):
        row = law.read_chunks(law.LAW_PATH)["nd-342-2025:d4:k3"]
        quote = row["text"].split(". ", 1)[1]
        triple = {"subject": "my_pham", "relation": "REQUIRES",
                  "object": "thể hiện cảnh báo bằng chữ và bảo đảm cung cấp thông tin đầy đủ",
                  "condition": "Quảng cáo trên báo hình có thời lượng dưới 30 giây",
                  "exception": "không phải đọc cảnh báo", "quote": quote}
        self.assertEqual(law.parse_completion(json.dumps({"triples": [triple]}), row), [triple])
        for field, value in (("quote", quote.replace("30 giây", "30s")),
                             ("condition", "dưới ba mươi giây"), ("exception", "được miễn cảnh báo")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                law.validate_triple({**triple, field: value}, row)
        with self.assertRaisesRegex(ValueError, "requires a condition"):
            law.validate_triple({**triple, "relation": "PERMITS_IF", "condition": ""}, row)
        with self.assertRaisesRegex(ValueError, "scope conflicts"):
            law.validate_triple({**triple, "subject": "thuc_pham"}, row)

        # The source contains both newlines and literal quotation marks from T15.
        row = law.read_chunks(law.LAW_PATH)["nd-15-2018:d27:k3"]
        triple = {"subject": "thuc_pham", "relation": "REQUIRES",
                  "object": "phải thể hiện khuyến cáo trong quảng cáo",
                  "condition": "Việc quảng cáo trên báo hình, báo nói với thời lượng ngắn dưới 15 giây",
                  "exception": 'không phải đọc "Thực phẩm này không phải là thuốc và không có tác dụng thay thế thuốc chữa bệnh"',
                  "quote": row["text"]}
        rows = {row["chunk_id"]: row}
        result = self.sync(rows, client=lambda _: json.dumps({"triples": [triple]}))
        self.assertFalse(result["errors"])
        law.export_reviews(self.export, law.current_entries(rows, self.state))
        with self.export.open(newline="", encoding="utf-8-sig") as source:
            record = next(csv.DictReader(source))
        self.assertEqual(record["citation"], row["citation"])
        self.assertEqual(record["source_text"], row["text"])
        self.assertEqual({key: record[key] for key in law.FIELDS}, triple)
        self.assertEqual(record["status"], "PENDING")
        self.assertEqual(law.apply_reviews(self.export, law.current_entries(rows, self.state)), 0)

    def test_review_source_text_is_immutable(self):
        self.sync()
        law.export_reviews(self.export, self.entries())
        self.edit_csv(source_text="modified", status="APPROVED", reviewer="tester")
        with self.assertRaisesRegex(ValueError, "source_text has been edited"):
            law.apply_reviews(self.export, self.entries())
        self.assertEqual(neo4j_loader.plan(self.rows, self.state)[2]["approved"], 0)

    def test_selective_cli_retry_preserves_reviewed_and_empty_chunks(self):
        reviewed_id = "luat-qc:d8:k3"
        retry_id = "nd-15-2018:d27:k6"
        empty_id = "nd-342-2025:d3"
        rows = law.read_chunks(law.LAW_PATH)
        workspace = self.path / "real"
        state_path = workspace / "state.json"
        output = self.path / "legal.csv"
        command = ["--workdir", str(workspace)]

        def run(args, code=0):
            with patch("sys.stdout", new=io.StringIO()) as stdout, patch("sys.stderr", new=io.StringIO()):
                self.assertEqual(cli.main(command + args), code)
                return json.loads(stdout.getvalue()) if stdout.getvalue() else None

        def response(identifier, relation, obj):
            row = rows[identifier]
            return json.dumps({"triples": [{"subject": row["product_scope"], "relation": relation,
                                         "object": obj, "condition": "", "exception": "", "quote": row["text"]}]})

        first = response(reviewed_id, "PROHIBITS", rows[reviewed_id]["text"])
        with patch.object(cli, "lazy_vllm", return_value=Mock(return_value=first)):
            run(["extract", "--chunk-id", reviewed_id])
        run(["review-export", str(output)])
        with output.open(newline="", encoding="utf-8-sig") as source:
            records = list(csv.DictReader(source))
        records[0].update(status="APPROVED", reviewer="tester")
        with output.open("w", newline="", encoding="utf-8-sig") as target:
            writer = csv.DictWriter(target, law.REVIEW_COLUMNS)
            writer.writeheader()
            writer.writerows(records)
        run(["review-apply", str(output)])
        reviewed = json.loads(state_path.read_text())["chunks"][reviewed_id]

        # Simulate a malformed completion on a targeted chunk and a valid empty response on another.
        selection = ["extract", "--chunk-id", retry_id, "--chunk-id", empty_id, "--chunk-id", retry_id]
        failed_client = Mock(side_effect=['{"triples":', '{"triples":[]}'])
        with patch.object(cli, "lazy_vllm", return_value=failed_client):
            failed = run(selection, code=1)
        state = json.loads(state_path.read_text())
        self.assertEqual(set(state["chunks"]), {reviewed_id, retry_id, empty_id})
        self.assertEqual(state["chunks"][reviewed_id], reviewed)
        self.assertIsNone(state["chunks"][retry_id]["proposals"])
        self.assertIn("JSON parse", state["chunks"][retry_id]["last_extraction_error"]["message"])
        self.assertEqual(state["chunks"][retry_id]["last_extraction_error"]["response_content"], '{"triples":')
        self.assertEqual(failed["outcomes"][retry_id]["status"], "ERROR")
        self.assertTrue(failed["outcomes"][retry_id]["response_saved"])
        self.assertEqual(failed["outcomes"][empty_id]["status"], "NO_PROPOSALS")
        original_revision = state["chunks"][retry_id]["revision"]

        fixed = response(retry_id, "REQUIRES", "quảng cáo phù hợp với nội dung đã được xác nhận")
        client = Mock(return_value=fixed)
        with patch.object(cli, "lazy_vllm", return_value=client):
            result = run(selection)
            run(selection)
            run(["extract", "--chunk-id", "unknown"], code=1)
            client.assert_called_once_with(rows[retry_id])
        state = json.loads(state_path.read_text())
        self.assertEqual(state["chunks"][reviewed_id], reviewed)
        self.assertEqual(state["chunks"][retry_id]["revision"], original_revision)
        self.assertNotIn("last_extraction_error", state["chunks"][retry_id])
        self.assertEqual(result["selected"], 2)
        self.assertEqual(result["outcomes"][retry_id], {"status": "PROPOSALS", "proposal_count": 1})
        self.assertEqual(result["outcomes"][empty_id]["status"], "NO_PROPOSALS")
        self.assertEqual(len(state["chunks"][retry_id]["proposals"]), 1)
        self.assertEqual(neo4j_loader.plan(rows, state)[2]["approved"], 1)

    def test_review_edit_reject_and_import_gate(self):
        self.sync()
        self.assertEqual(neo4j_loader.plan(self.rows, self.state)[2]["approved"], 0)
        law.export_reviews(self.export, self.entries())
        self.edit_csv(status="APPROVED", reviewer="tester", object="mã đã chỉnh")
        self.assertEqual(law.apply_reviews(self.export, self.entries()), 1)
        self.assertEqual(law.apply_reviews(self.export, self.entries()), 0)
        proposal = next(iter(self.state["chunks"][self.identifier]["proposals"].values()))
        self.assertNotEqual(proposal["original"]["object"], proposal["history"][0]["triple"]["object"])
        self.assertEqual(neo4j_loader.plan(self.rows, self.state)[2]["approved"], 1)
        self.edit_csv(status="REJECTED", reviewer="tester")
        with self.assertRaisesRegex(ValueError, "stale"):
            law.apply_reviews(self.export, self.entries())
        law.export_reviews(self.export, self.entries())
        self.edit_csv(status="REJECTED")
        self.assertEqual(law.apply_reviews(self.export, self.entries()), 1)
        self.assertEqual(neo4j_loader.plan(self.rows, self.state)[2]["approved"], 0)

    def test_update_retry_partial_and_explicit_removal(self):
        self.sync()
        original = self.state["chunks"][self.identifier]["revision"]
        self.assertEqual(self.sync()["unchanged"], 1)
        new = {self.identifier: {**self.row, "text": "Nguồn đã chỉnh."}}
        failed = self.sync(new, client=lambda _: "bad JSON")
        self.assertIn(self.identifier, failed["errors"])
        self.assertEqual(self.state["retired"][0]["revision"], original)
        self.assertEqual(self.sync(new)["extracted"], 1)
        another = {self.identifier + "_other": self.row}
        self.sync(another)
        self.assertIn(self.identifier, self.state["chunks"])
        self.sync(another, removals=[self.identifier])
        self.assertNotIn(self.identifier, self.state["chunks"])

    def test_bolt_driver_error_is_reported(self):
        from neo4j import GraphDatabase
        from neo4j.exceptions import ServiceUnavailable

        with patch.dict(os.environ, {"NEO4J_URI": "bolt://127.0.0.1:1", "NEO4J_PASSWORD": "fixture"}):
            with patch.object(GraphDatabase, "driver", side_effect=ServiceUnavailable("fixture unavailable")):
                with self.assertRaisesRegex(RuntimeError, "Neo4j load failed .*fixture unavailable"):
                    neo4j_loader.write_graph([], [], [])

    def test_workspace_blocks_mock_load_and_cross_mode(self):
        with law.workspace(self.path, "mock") as (_, save):
            save()
        with self.assertRaisesRegex(ValueError, "mode mismatch"):
            with law.workspace(self.path, "real"):
                pass
        with patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit):
            cli.main(["--workdir", str(self.path), "--mock", "load"])


class SubstanceTests(unittest.TestCase):
    def test_http_rate_limit_retry(self):
        limit = HTTPError("https://fixture.invalid", 429, "rate limited", {"Retry-After": "2"}, None)
        with patch.object(http, "urlopen", side_effect=[limit, io.BytesIO(b'{"results": []}')]) as open_url:
            with patch.object(http.time, "sleep") as wait:
                self.assertEqual(http.fetch_json("https://fixture.invalid"), {"results": []})
                wait.assert_called_once_with(2)
                self.assertEqual(open_url.call_count, 2)

    def test_openfda_cache_normalization_dedup_and_ambiguity(self):
        record = {"unii": "AAAAAAAAAA", "names": [None, {"name": None},
                  {"name": " Name A ", "display_name": True},
                  {"name": "Other A"}, {"name": "other a"}], "version": "1"}
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            result = {"meta": {"results": {"total": 1}}, "results": [record]}
            with patch.object(substance, "fetch_json", return_value=result) as fetch:
                report = substance.lookup(["Name A", "Other A", "Name A"], cache)
                self.assertEqual(fetch.call_count, 6)
                self.assertEqual(len(report["substances"]), 1)
                self.assertEqual(report["substances"][0]["aliases"], ["Other A"])
                self.assertEqual(substance.lookup(["Name A"], cache)["substances"][0]["unii"], "AAAAAAAAAA")
                self.assertEqual(fetch.call_count, 6)
            result = {"meta": {"results": {"total": 2}}, "results": [record, {**record, "unii": "BBBBBBBBBB"}]}
            with patch.object(substance, "fetch_json", return_value=result):
                self.assertEqual(substance.lookup(["Name A"], cache, refresh=True)["queries"]["Name A"]["status"],
                                 "AMBIGUOUS")


@unittest.skipUnless(os.environ.get("T16_LOCAL_NEO4J_TEST") == "1", "opt-in isolated local Neo4j")
class Neo4jTests(unittest.TestCase):
    def test_batch_idempotency_provenance_and_retirement(self):
        from neo4j import GraphDatabase

        suffix = uuid4().hex
        row = next(iter(law.read_chunks(cli.mock_source(), mock=True).values()))
        row = {**row, "doc_id": "test-" + suffix, "chunk_id": f"test-{suffix}:d1:k1"}
        rows = {row["chunk_id"]: row}
        state = {"chunks": {}, "retired": []}
        law.extract_chunks(rows, {}, state, lambda: None, cli.mock_extract)
        entry = next(iter(state["chunks"].values()))
        proposal = next(iter(entry["proposals"].values()))
        proposal["history"].append({"triple": proposal["original"], "status": "APPROVED",
                                    "reviewer": "integration-fixture", "reviewed_at": law.timestamp(), "note": ""})
        retired, legal, _ = neo4j_loader.plan(rows, state)
        ingredients = [{"unii": suffix[:10].upper(), "name": "Fixture", "aliases": ["Fixture alias"],
                        "name_keys": ["fixture", "fixture alias"],
                        "source": {"id": suffix, "provider": "integration fixture"}}]
        for _ in range(2):
            neo4j_loader.write_graph(retired, legal, ingredients, batch_size=1)
        uri = os.environ["NEO4J_URI"]
        with GraphDatabase.driver(uri, auth=("neo4j", os.environ["NEO4J_PASSWORD"])) as driver:
            records, _, _ = driver.execute_query(
                """MATCH (a:LegalAssertion)-[:SUPPORTED_BY]->(c:LawChunk)<-[:HAS_CHUNK]-(d:LegalDocument)
                   WHERE c.chunk_id = $chunk AND a.active
                   RETURN a.quote AS quote, c.citation AS citation, d.doc_id AS doc""",
                chunk=row["chunk_id"])
            self.assertEqual([record.data() for record in records],
                             [{"quote": row["text"], "citation": row["citation"], "doc": row["doc_id"]}])
            records, _, _ = driver.execute_query(
                """MATCH (:Substance {unii: $unii})-[:DESCRIBED_BY]->(:SubstanceSource)-[:RECORDS_NAME]->(n)
                   RETURN count(n) AS count""", unii=ingredients[0]["unii"])
            self.assertEqual(records[0]["count"], 2)
            proposal["history"][-1]["status"] = "REJECTED"
            retired, legal, _ = neo4j_loader.plan(rows, state)
            neo4j_loader.write_graph(retired, legal, [], batch_size=1)
            records, _, _ = driver.execute_query(
                """MATCH (a:LegalAssertion)-[:SUPPORTED_BY]->(c:LawChunk {chunk_id: $chunk})
                   RETURN a.active AS active""", chunk=row["chunk_id"])
            self.assertEqual([record["active"] for record in records], [False])
