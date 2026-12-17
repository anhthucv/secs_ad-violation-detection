import importlib.util
import os
import unittest
from pathlib import Path

HAS_PYSPARK = importlib.util.find_spec("pyspark") is not None


@unittest.skipUnless(HAS_PYSPARK, "install streaming/requirements.txt")
class CandidateTests(unittest.TestCase):
    def test_routes_edge_cases_without_dropping_rows(self):
        from pyspark.sql import functions as F

        from streaming.candidates import CandidateRule, load_rule, route_candidates
        from streaming.job import local_session

        # The first Spark context launches the JVM that later suite cases reuse.
        spark = local_session(kafka=os.environ.get("SE363_SPARK_KAFKA_INTEGRATION") == "1")
        self.addCleanup(spark.stop)
        hit = [("demo-fast-weight-loss",)]
        entity = [("PRODUCT",)]
        frame = spark.createDataFrame(
            [
                (0, "valid", "giảm cân cấp tốc", "success", hit, "skipped", None),
                (1, "valid", "khác", "no_match", [], "skipped", None),
                (2, "valid", "thiếu phrase", "error", None, "skipped", None),
                (3, "valid", "có phrase", "success", hit, "error", None),
                (4, "valid", "\u2003\n", "skipped", None, "skipped", None),
                (5, "invalid", None, "skipped", None, "skipped", None),
                (6, "valid", "có phrase", "success", hit, "success", entity),
                (7, "valid", "có phrase", "success", hit, "no_match", []),
                (8, "valid", "khác", "no_match", [], "success", entity),
                (9, "valid", "khác", "no_match", [], "no_match", []),
                (10, "valid", "khác", "no_match", [], "no_match", None),
                (11, "valid", "có phrase", "success", hit, "success", []),
                (12, "valid", "thiếu phrase", "success", [], "no_match", []),
                (13, "valid", None, "skipped", None, "skipped", None),
                (14, None, "có phrase", "success", hit, "success", entity),
                (15, "valid", "thiếu NER", "no_match", [], None, None),
                (16, "valid", "phrase khác", "success", [("other-phrase",)], "no_match", []),
                (17, "valid", "thiếu phrase", "no_match", hit, "no_match", []),
                (18, "valid", "V.I KH.U Ẩ.N", "no_match", [], "skipped", None),
                (19, "valid", "V.I KH.U Ẩ.N", "error", None, "skipped", None),
            ],
            "offset int, status string, normalized_text string, phrase_status string, "
            "phrase_matches array<struct<phrase_id:string>>, ner_status string, entities array<struct<type:string>>",
        )
        frame = frame.withColumn("obfuscated", F.col("offset").isin(18, 19))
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
                ("candidate", True, "configured_phrase_match"),
                ("candidate", True, "configured_phrase_match"),
                ("not_candidate", False, "no_configured_phrase"),
                ("not_candidate", False, "no_configured_phrase"),
                ("review", False, "ner_unavailable"),
                ("review", False, "ner_unavailable"),
                ("review", False, "phrase_unavailable"),
                ("review", False, "normalization_unavailable"),
                ("review", False, "input_status_unavailable"),
                ("review", False, "ner_unavailable"),
                ("not_candidate", False, "no_configured_phrase"),
                ("review", False, "phrase_unavailable"),
                ("candidate", True, "obfuscated_text"),
                ("review", False, "phrase_unavailable"),
            ],
        )
        strict = route_candidates(frame, CandidateRule("require-ner", rule.phrase_ids, True))
        self.assertEqual(
            [(row.route, row.candidate_reason) for row in strict.where("offset in (0, 1, 3, 6, 7, 8, 9)").orderBy("offset").collect()],
            [("review", "ner_unavailable"), ("review", "ner_unavailable"), ("review", "ner_error"),
             ("candidate", "configured_phrase_match"), ("candidate", "configured_phrase_match"),
             ("not_candidate", "no_configured_phrase"), ("not_candidate", "no_configured_phrase")],
        )
