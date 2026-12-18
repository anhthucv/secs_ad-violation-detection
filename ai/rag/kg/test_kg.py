import csv
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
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
        with patch.dict(os.environ, {"VLLM_BASE_URL": "http://fixture.invalid/v1", "VLLM_MODEL": "fixture"}):
            response = {"choices": [{"finish_reason": "stop",
                                    "message": {"content": cli.mock_extract(self.row)}}]}
            with patch.object(law, "fetch_json", side_effect=[{"data": [{"id": "fixture"}]}, response]) as fetch:
                self.assertEqual(law.vllm_client()(self.row), cli.mock_extract(self.row))
                request = fetch.call_args.args[0]
                self.assertTrue(request.full_url.endswith("/v1/chat/completions"))
                payload = json.loads(request.data)
                self.assertEqual(payload["response_format"]["type"], "json_schema")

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
