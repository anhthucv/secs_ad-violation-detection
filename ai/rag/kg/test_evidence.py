"""Synthetic fixtures for local integration. They are never used for scientific acceptance."""
import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from unittest.mock import patch

from . import __main__ as cli
from . import evidence, law, neo4j_loader, substance
from .ner_input import read_mentions


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def approve_csv(path, entries, fields, validate, status="APPROVED"):
    law.export_reviews(path, entries, fields)
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        rows = list(reader)
    for row in rows:
        row.update(status=status, reviewer="local-fixture-reviewer")
    with path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, law.review_columns(fields))
        writer.writeheader()
        writer.writerows(rows)
    return law.apply_reviews(path, entries, fields, validate)


def fda_record(unii, primary, *aliases):
    return {"unii": unii, "version": "1", "names": [{"name": primary, "display_name": True},
                                                   *({"name": alias} for alias in aliases)]}


class LookupRegression(unittest.TestCase):
    def test_case_synonyms_legacy_negative_and_unii(self):
        ascorbic = fda_record("PQ6CK8PD0R", "Ascorbic Acid", "VITAMIN C", "L-ASCORBIC ACID")
        niacin = fda_record("25X51I8RD4", "NIACINAMIDE")
        names = ["ASCORBIC ACID", "Ascorbic Acid", "VITAMIN C", "L-ASCORBIC ACID", "NIACINAMIDE",
                 "UNII:PQ6CK8PD0R"]

        def api(request):
            expression = parse_qs(urlsplit(request.full_url).query)["search"][0]
            if expression == 'names.name:"NIACINAMIDE"':
                record = niacin
            elif expression in {'names.name:"Ascorbic Acid"', 'names.name:"VITAMIN C"',
                                'names.name:"L-ASCORBIC ACID"', 'unii:"PQ6CK8PD0R"'}:
                record = ascorbic
            else:
                raise RuntimeError("HTTP 404")
            return {"meta": {"results": {"total": 1}}, "results": [record]}

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            legacy = path / (law.digest("ascorbic acid") + ".json")
            law.atomic_json(legacy, {"meta": {"results": {"total": 0}}, "results": []})
            with patch.object(substance, "fetch_json", side_effect=api):
                result = substance.lookup(names, path)
            self.assertEqual({key: item["status"] for key, item in result["queries"].items()},
                             dict.fromkeys(names, "MATCHED"))
            self.assertEqual(result["queries"]["NIACINAMIDE"]["unii"], "25X51I8RD4")
            self.assertTrue(all(result["queries"][name]["unii"] == "PQ6CK8PD0R"
                                for name in (*names[:4], names[-1])))
            self.assertEqual(len(result["substances"]), 2)
            report = path / "substances.json"
            law.atomic_json(report, result)
            self.assertEqual(len(substance.load_report(report)), 2)
            result["substances"][0]["source"]["url"] = "https://example.invalid"
            law.atomic_json(report, result)
            with self.assertRaisesRegex(ValueError, "source metadata"):
                cli.run(cli_args(path, "load", "--dry-run", "--with-substances"))

    def test_distinct_error_status(self):
        for message, status in (("HTTP 404", "NOT_FOUND"), ("HTTP 503", "API_ERROR"),
                                ("HTTP 429: retry after 90s", "RATE_LIMITED")):
            with tempfile.TemporaryDirectory() as folder:
                with patch.object(substance, "fetch_json", side_effect=RuntimeError(message)):
                    self.assertEqual(substance.lookup(["Sample"], Path(folder))["queries"]["Sample"]["status"],
                                     status)


def cli_args(workdir, *commands):
    from argparse import Namespace
    return Namespace(workdir=workdir, command=commands[0], mock=False, chunks=None,
                     pubmed=None, mapping=None, batch_size=100, dry_run="--dry-run" in commands,
                     with_substances="--with-substances" in commands)


class PipelineFixtures(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name)
        raw = fda_record("ZZZZZZZZZZ", "Fixture substance")
        self.ingredients = [substance.parse_record(raw, {"meta": {}, "retrieved_at": law.timestamp()}, "fixture")]
        self.state = {"chunks": {}, "retired": []}
        self.science = {"chunks": {}, "retired": []}
        self.triple = {"unii": "ZZZZZZZZZZ", "mention": "Fixture substance", "use": "fixture endpoint",
                       "stance": "SUPPORTS", "quote": "Fixture substance improved the fixture endpoint.",
                       "context": "Synthetic study."}
        self.raw_study = {"reference": {"pmid": "999999999999", "doc": "fixture-paper"},
                          "body": "Synthetic study. Fixture substance improved the fixture endpoint.",
                          "version": "1", "withdrawn": False}
        self.export = self.path / "papers.jsonl"
        self.map = self.path / "mapping.json"
        self.csv = self.path / "review.csv"
        law.atomic_json(self.map, {"pmid": "reference.pmid", "doc_id": "reference.doc", "text": "body",
                                   "withdrawn": "withdrawn", "version": "version"})

    def read(self, *rows):
        write_jsonl(self.export, rows)
        return evidence.read_pubmed(self.export, self.map)

    def prepare(self):
        with_negative = {**self.raw_study, "reference": {"pmid": "999999999998", "doc": "fixture-negative"},
                         "body": "Synthetic study. Fixture substance did not improve the fixture endpoint."}
        uncertain = {**self.raw_study, "reference": {"pmid": "999999999997", "doc": "fixture-uncertain"},
                     "body": "Synthetic study. Evidence for Fixture substance was insufficient."}
        triples = {"999999999999": self.triple,
                   "999999999998": {**self.triple, "stance": "REFUTES",
                                    "quote": "Fixture substance did not improve the fixture endpoint."},
                   "999999999997": {**self.triple, "stance": "INSUFFICIENT",
                                    "quote": "Evidence for Fixture substance was insufficient."}}
        papers = self.read(self.raw_study, with_negative, uncertain)
        validate = evidence.study_validator(self.ingredients)

        def client(row):
            return json.dumps({"triples": [triples[row["pmid"]]]})

        counts = law.extract_chunks(papers, evidence.study_issues(papers), self.science, lambda: None,
                                    client, parse=evidence.study_parser(validate))
        self.assertEqual(counts["extracted"], 3)
        entries = list(law.current_entries(papers, self.science, {}))
        self.assertEqual(evidence.plan(entries, [], validate), ([], []))
        self.assertEqual(approve_csv(self.csv, entries, evidence.STUDY_FIELDS, validate), 3)
        fixture = next(iter(law.read_chunks(cli.mock_source(), mock=True).values()))
        fixture = {**fixture, "chunk_id": "fixture:d1:k1:a", "diem": "a", "citation": "Điều 1 khoản 1 điểm a"}
        laws = {fixture["chunk_id"]: fixture}
        law.extract_chunks(laws, {}, self.state, lambda: None, cli.mock_extract)
        approve_csv(self.csv, list(law.current_entries(laws, self.state)), law.FIELDS, law.validate_triple)
        retired, legal, _ = neo4j_loader.plan(laws, self.state)
        approved_law = evidence.legal_sources(legal)
        assert_id = next(iter(approved_law))
        claim_rows = self.path / "claims.jsonl"
        write_jsonl(claim_rows, [{"assertion_id": assert_id, "scope": "my_pham", "use": "fixture endpoint",
                                  "advertised_claim": "quảng cáo công dụng thử nghiệm"}])
        proposals = {}
        self.assertEqual(evidence.add_claims(claim_rows, proposals, approved_law), 1)
        self.assertEqual(evidence.add_claims(claim_rows, proposals, approved_law), 0)
        claims = evidence.current_claims(proposals, approved_law)
        self.assertEqual(evidence.plan(entries, claims, validate)[1], [])
        approve_csv(self.csv, claims, evidence.CLAIM_FIELDS, evidence.validate_claim)
        research, applicability = evidence.plan(entries, claims, validate)
        return papers, laws, validate, claims, retired, legal, research, applicability

    def test_parquet_only_ingredient_success(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        schema = pa.schema([("ner_status", pa.string()), ("ner_model_version", pa.string()),
                            ("normalized_text", pa.string()), ("post_id", pa.string()),
                            ("entities", pa.list_(pa.struct([("type", pa.string()), ("text", pa.string()),
                                                              ("start", pa.int32()), ("end", pa.int32()),
                                                              ("score", pa.float64())])))])
        mention = {"type": "ACTIVE_INGREDIENT", "text": "Ascorbic Acid", "start": 0, "end": 13, "score": .9}
        rows = [{"post_id": "fixture", "normalized_text": "Ascorbic Acid", "ner_status": "success",
                 "ner_model_version": "fixture-v1", "entities": [mention, {**mention, "type": "PRODUCT"}]}]
        rows += [{**rows[0], "post_id": "ignored", "ner_status": "skipped"}]
        parquet = self.path / "ner.parquet"
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), parquet)
        mentions = read_mentions(parquet)
        self.assertEqual(list(mentions), ["Ascorbic Acid"])
        self.assertEqual(mentions["Ascorbic Acid"][0]["post_id"], "fixture")
        self.assertEqual(mentions["Ascorbic Acid"][0]["end"], 13)
        args = cli_args(self.path, "ner-substances")
        args.parquet, args.refresh = parquet, False
        with patch.object(substance, "lookup", return_value={"queries": {}, "substances": []}) as lookup:
            cli.run(args)
        self.assertEqual(lookup.call_args.args[0], ["Ascorbic Acid"])
        self.assertTrue((self.path / "ner-substances.json").exists())
        pq.write_table(pa.Table.from_pylist(rows[-1:], schema=schema), parquet)
        cli.run(args)
        report = json.loads((self.path / "ner-substances.json").read_text())
        self.assertEqual(report["mentions"], {})
        self.assertEqual(report["queries"], {})

    def test_pubmed_mapping_must_be_an_object(self):
        law.atomic_json(self.map, [])
        with self.assertRaisesRegex(ValueError, "invalid field mapping"):
            self.read(self.raw_study)

    def test_study_cli_keeps_extraction_pending_until_csv_review(self):
        from contextlib import redirect_stdout
        from io import StringIO

        self.read(self.raw_study)
        args = ["--workdir", str(self.path), "--pubmed", str(self.export), "--mapping", str(self.map)]
        report_path = self.path / "substances.json"
        law.atomic_json(report_path, {"substances": []})
        with patch.object(cli, "lazy_vllm", return_value=lambda _: self.fail("empty candidates called vLLM")):
            with redirect_stdout(StringIO()) as out:
                self.assertEqual(cli.main([*args, "study-extract"]), 0)
                self.assertEqual(json.loads(out.getvalue())["extracted"], 1)
        law.atomic_json(report_path, {"substances": self.ingredients})
        with patch.object(cli, "lazy_vllm", return_value=lambda _: json.dumps({"triples": [self.triple]})):
            with redirect_stdout(StringIO()) as out:
                self.assertEqual(cli.main([*args, "study-extract"]), 0)
                self.assertEqual(json.loads(out.getvalue())["extracted"], 1)
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(cli.main([*args, "load", "--dry-run"]), 0)
            self.assertEqual(json.loads(out.getvalue())["studies"], 0)
        state = json.loads((self.path / "state.json").read_text())
        paper = self.read(self.raw_study)
        entries = list(law.current_entries(paper, state["science"], {}))
        approve_csv(self.csv, entries, evidence.STUDY_FIELDS, evidence.study_validator(self.ingredients))
        law.atomic_json(self.path / "state.json", state)
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(cli.main([*args, "load", "--dry-run"]), 0)
            self.assertEqual(json.loads(out.getvalue())["studies"], 1)

    def test_verbatim_review_and_source_withdrawal(self):
        papers, laws, validate, claims, _, legal, research, applicability = self.prepare()
        self.assertEqual({item["stance"] for item in research}, set(evidence.STANCES))
        self.assertEqual(len(applicability), 1)
        with self.assertRaisesRegex(ValueError, "verbatim"):
            validate({**self.triple, "quote": "fabricated"}, papers["999999999999"])
        with self.assertRaisesRegex(ValueError, "unique known UNII"):
            validate({**self.triple, "unii": "0000000000"}, papers["999999999999"])
        changed = {**papers["999999999999"], "version": "2", "withdrawn": True}
        new = {**papers, "999999999999": changed}
        entries = law.current_entries(new, self.science, evidence.study_issues(new))
        current, _ = evidence.plan(entries, claims, validate)
        self.assertEqual({item["stance"] for item in current}, {"REFUTES", "INSUFFICIENT"})
        self.assertNotEqual(neo4j_loader.publication_token(laws, papers, legal, research, applicability),
                            neo4j_loader.publication_token(laws, new, legal, current, applicability))
        entries = list(law.current_entries(papers, self.science, {}))
        approve_csv(self.csv, entries, evidence.STUDY_FIELDS, validate, status="REJECTED")
        self.assertEqual(evidence.plan(entries, claims, validate)[0], [])

    @unittest.skipUnless(os.environ.get("T16_LOCAL_NEO4J_TEST") == "1", "local test instance")
    def test_complete_graph_and_fail_closed_snapshot(self):
        from neo4j import GraphDatabase

        papers, laws, validate, claims, retired, legal, research, applicability = self.prepare()
        snapshot = neo4j_loader.publication_token(laws, papers, legal, research, applicability)
        query = Path(__file__).with_name("acceptance.cypher").read_text()
        for _ in range(2):
            neo4j_loader.write_graph(retired, legal, self.ingredients, batch_size=1,
                                     research=research, claims=applicability, snapshot=snapshot)
        with GraphDatabase.driver(os.environ["NEO4J_URI"], auth=("neo4j", os.environ["NEO4J_PASSWORD"])) as driver:
            def run(token):
                return driver.execute_query(query, snapshot=token, unii="ZZZZZZZZZZ", scope="my_pham").records

            returned = run(snapshot)
            self.assertEqual(len(returned), 3)
            self.assertEqual({row["stance"] for row in returned}, set(evidence.STANCES))
            self.assertTrue(all(row["citation"] == "Điều 1 khoản 1 điểm a" and row["point"] == "a" for row in returned))
            revised = {**papers, "999999999999": {**papers["999999999999"], "version": "2", "withdrawn": True}}
            revised_entries = list(law.current_entries(revised, self.science, evidence.study_issues(revised)))
            valid_research, valid_claims = evidence.plan(revised_entries, claims, validate)
            revised_token = neo4j_loader.publication_token(laws, revised, legal, valid_research, valid_claims)
            self.assertEqual(run(revised_token), [])
            neo4j_loader.write_graph(retired, legal, self.ingredients, research=valid_research,
                                     claims=valid_claims, snapshot=revised_token)
            self.assertEqual({row["stance"] for row in run(revised_token)}, {"REFUTES", "INSUFFICIENT"})
            self.assertEqual(run(snapshot), [])
            approve_csv(self.csv, claims, evidence.CLAIM_FIELDS, evidence.validate_claim, status="REJECTED")
            updated_studies, updated_claims = evidence.plan(revised_entries, claims, validate)
            updated = neo4j_loader.publication_token(laws, revised, legal, updated_studies, updated_claims)
            self.assertEqual(run(updated), [])
            neo4j_loader.write_graph(retired, legal, self.ingredients, research=updated_studies,
                                     claims=updated_claims, snapshot=updated)
            self.assertEqual(run(updated), [])
            self.assertEqual(run(snapshot), [])
