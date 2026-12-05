import importlib.util
import os
import unittest
from pathlib import Path

HAS_PYSPARK = importlib.util.find_spec("pyspark") is not None


@unittest.skipUnless(HAS_PYSPARK, "install streaming/requirements.txt")
class CandidateTests(unittest.TestCase):
    def test_routes_edge_cases_without_dropping_rows(self):
        from streaming.candidates import CandidateRule, load_rule, route_candidates
        from streaming.job import local_session

        # The first Spark context launches the JVM that later suite cases reuse.
        spark = local_session(kafka=os.environ.get("SE363_SPARK_KAFKA_INTEGRATION") == "1")
        self.addCleanup(spark.stop)
        hit = [("demo-fast-weight-loss",)]
        frame = spark.createDataFrame(
            [
                (0, "valid", "giảm cân cấp tốc", "success", hit, "skipped"),
                (1, "valid", "khác", "no_match", [], "skipped"),
                (2, "valid", "thiếu phrase", "error", None, "skipped"),
                (3, "valid", "có phrase", "success", hit, "error"),
                (4, "valid", "\u2003\n", "skipped", None, "skipped"),
                (5, "invalid", None, "skipped", None, "skipped"),
            ],
            "offset int, status string, normalized_text string, phrase_status string, "
            "phrase_matches array<struct<phrase_id:string>>, ner_status string",
        )
        rule = load_rule(Path("streaming/dictionaries/demo-candidate-rule.json"))
        data = route_candidates(frame, rule)
        self.assertEqual(
            [(row.route, row.is_candidate, row.candidate_reason)
             for row in data.orderBy("offset").toLocalIterator()],
            [
                ("candidate", True, "configured_phrase_match"),
                ("not_candidate", False, "no_configured_phrase"),
                ("review", False, "phrase_unavailable"),
                ("review", False, "ner_error"),
                ("not_candidate", False, "empty_text"),
                ("invalid", False, "invalid_record"),
            ],
        )
        strict = route_candidates(frame, CandidateRule("require-ner", rule.phrase_ids, True))
        self.assertEqual(strict.where("offset=0").first().candidate_reason, "ner_unavailable")
