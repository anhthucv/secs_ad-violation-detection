"""Crawler-shaped fixtures and local Spark/Parquet acceptance for T29."""

import csv
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from dataset.t29.embedding import DIMENSION, validate_vector
from dataset.t29.job import deduplicate, read_inputs, run, scope_posts
from dataset.t29.rules import content_key, media_refs, parse_line, scope_result
from dataset.t29.verify import verify
from streaming.job import local_session

REVISION = "0" * 40
BASE_TEXT = "Mẫu quảng cáo viên uống collagen giới thiệu thành phần và cách dùng."
CONTACT_TEXT = BASE_TEXT + " Liên hệ 𝟎𝟗𝟖𝟖.𝟐𝟎𝟖.𝟓𝟓𝟎, demo@example.invalid hoặc https://zalo.me/test."


def post(post_id, text=BASE_TEXT, **fields):
    return {"post_id": post_id, "platform": post_id.split(":", 1)[0], "post_text": text, **fields}


def jsonl(path, rows):
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
                    encoding="utf-8-sig")
    return str(path)


class RuleTests(unittest.TestCase):
    def test_check_shape_and_original_labels(self):
        for value, expected in [
            ("{", "malformed_json_or_unicode"),
            ("[]", "expected_json_object"),
            ('{"post_text":"x"}', "invalid_post_id"),
            ('{"post_id":"id","post_text":42}', "invalid_post_text"),
            ('{"post_id":"id","media_path":[]}', "invalid_media_path"),
            ('{"post_id":"id","media_path":["a.jpg",1]}', "invalid_media_path"),
            ('{"post_id":"id","media_path":["a.jpg"," "]}', "invalid_media_path"),
        ]:
            with self.subTest(value=value):
                self.assertEqual(parse_line(value, 0, "file", 1)["check_error"], expected)
        row = parse_line('\ufeff{"post_id":"tiki:1","platform":"tiki","label":0}', 0, "file", 1)
        self.assertEqual(row["label_json"], "0")
        self.assertEqual(json.loads(row["record_json"])["label"], 0)

    def test_media_path_shapes(self):
        paths = ["media/có.jpg", "https://example.invalid/v.mp4"]
        for value, stored, refs in [
            (None, None, None),
            ("data\\media\\a.jpg", "data\\media\\a.jpg", [("data\\media\\a.jpg", False)]),
            ("https://example.invalid/v.mp4", "https://example.invalid/v.mp4", [("https://example.invalid/v.mp4", False)]),
            ("[a].jpg", "[a].jpg", [("[a].jpg", False)]),
            (paths, json.dumps(paths, ensure_ascii=False), [(paths[0], False), (paths[1], True)]),
        ]:
            with self.subTest(value=value):
                row = parse_line(json.dumps({"post_id": "tiki:1", "media_path": value}), 0, "file", 1)
                self.assertIsNone(row["check_error"])
                self.assertEqual(row["media_path"], stored)
                self.assertEqual(json.loads(row["record_json"])["media_path"], value)
                if refs:
                    self.assertEqual(media_refs(row["media_path"]), refs)

    def test_scope_reasons(self):
        cases = [
            (None, None, "rong_khong_media"),
            (" ", "media.jpg", "rong_can_ocr"),
            ("{{template}}", None, "mau_quang_cao_hong"),
            ("中文" * 16, None, "tieng_trung"),
            ("Collagen", None, "qua_ngan"),
            ("Chiếc áo vải màu xanh đi dạo vào cuối tuần.", None, "ngoai_tu_vung_pham_vi"),
        ]
        for text, media, reason in cases:
            with self.subTest(reason=reason):
                self.assertEqual(scope_result(text, media), (reason, None))
        self.assertEqual(scope_result(BASE_TEXT, None), (None, "lam_dep"))

    def test_dedup_key_and_vector_validation(self):
        self.assertEqual(content_key(" A\t\u00a0B\n "), "a b")
        self.assertNotEqual(content_key("A.B"), content_key("AB"))
        for vector in ([1.0], [0.0] * DIMENSION, [math.nan] + [0.0] * (DIMENSION - 1)):
            with self.assertRaises(ValueError):
                validate_vector(vector)
        validate_vector([1.0] + [0.0] * (DIMENSION - 1))


class SparkBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = local_session()
        cls.spark.sparkContext.setLogLevel("ERROR")

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_cross_source_parquet_with_stub_vectors(self):
        class StubEncoder:
            """Record mask coverage through the vector value without downloaded weights."""

            def __init__(self, _path, _device):
                pass

            def encode(self, texts, batch_size):
                assert len(texts) <= batch_size
                return [[0.0, 1.0] + [0.0] * (DIMENSION - 2) if "[SĐT]" in text
                        else [1.0] + [0.0] * (DIMENSION - 1) for text in texts]

        with tempfile.TemporaryDirectory(prefix="t29-test-") as tmp:
            root = Path(tmp)
            (root / "data/media").mkdir(parents=True)
            (root / "data/media/post.jpg").write_bytes(b"media")
            (root / "data/media/orphan.jpg").write_bytes(b"orphan")
            facebook = jsonl(root / "facebook.jsonl", [
                post("facebookads:1", CONTACT_TEXT, label="Vi phạm", media_path="data\\media\\post.jpg",
                     claim_text="Nhãn do bộ dữ liệu cung cấp"),
                post("facebookads:2", "Chiếc áo vải màu xanh đi dạo vào cuối tuần."),
                post("facebookads:3", None, media_path="data/media/post.jpg"),
            ])
            tiki = jsonl(root / "tiki.jsonl", [
                post("tiki:1", "  " + CONTACT_TEXT.upper().replace(" ", "\t") + "  ", label="NEI",
                     media_path="data/media/orphan.jpg"),
                post("tiki:2", CONTACT_TEXT.replace("collagen", "colla.gen"), search_keyword="collagen"),
                post("tiki:3", "Thực phẩm bảo vệ sức khỏe, đọc kỹ hướng dẫn trước khi dùng.", label=None),
                # Same token set as tiki:3. A shared MinHash bucket is insufficient to dedup.
                post("tiki:4", "bảo vệ Thực phẩm sức khỏe, đọc kỹ hướng dẫn trước khi dùng.", label=None),
            ])
            manifest = root / "manifest.csv"
            manifest.write_text("path,size\n__rows__,3\ndata/media/post.jpg,5\n", encoding="utf-8")
            output = str(root / "run")
            summary = run(self.spark, inputs=[facebook, tiki], bases=[str(root)] * 2,
                          references=[str(manifest), None], output=output, dataset_version="fixture-v1",
                          model_path="stub", revision=REVISION, batch_size=2, encoder_factory=StubEncoder)
            self.assertEqual(summary["status"], "embedded")
            self.assertEqual(json.loads(summary["decisions"]), {"kept": 5, "rejected": 2})
            self.assertEqual(summary["duplicate_only_media"], 0)
            self.assertEqual((summary["cross_source_duplicate_groups"], summary["cross_source_duplicate_rows"]), (1, 2))

            def read(table):
                return self.spark.read.parquet(f"{output}/{table}")

            checks = {row.input_index: row for row in read("input_checks").collect()}
            self.assertTrue(checks[0].manifest_rows_match)
            self.assertEqual((checks[0].referenced_media, checks[0].orphan_media), (1, 1))
            decisions = {row.post_id: row for row in read("decisions").collect()}
            self.assertEqual((decisions["tiki:1"].status, decisions["tiki:1"].dup_of), ("kept", None))
            self.assertEqual(decisions["facebookads:3"].reject_reason, "rong_can_ocr")
            posts = {row.post_id: row for row in read("posts").collect()}
            self.assertEqual(set(posts), {"facebookads:1", "tiki:1", "tiki:2", "tiki:3", "tiki:4"})
            first = posts["facebookads:1"]
            self.assertEqual((first.phone_masks, first.email_masks, first.zalo_masks), (1, 1, 1))
            self.assertEqual(first.embedding[:2], [0.0, 1.0])
            self.assertEqual((first.dataset_version, first.source, first.model_version),
                             ("fixture-v1", "facebook", f"BAAI/bge-m3@{REVISION}"))
            self.assertEqual(first.label, "Vi phạm")
            self.assertEqual(first.product_category, "lam_dep")
            self.assertNotIn("demo@example.invalid", first.record_json)
            self.assertEqual(json.loads(first.record_json)["post_text"], first.post_text)
            self.assertEqual(read("posts").schema["embedding"].dataType.simpleString(), "array<float>")
            self.assertIsNone(posts["tiki:2"].label)
            self.assertEqual(posts["tiki:2"].search_keyword, "collagen")
            stats = {(r.stage, r.platform, r.label): r.row_count for r in read("statistics").collect()}
            self.assertEqual(stats["embedded", "tiki", None], 3)
            self.assertEqual(stats["kept", "facebookads", "Vi phạm"], 1)
            self.assertEqual(stats["kept", "tiki", "NEI"], 1)
            self.assertEqual(read("run_summary").first().status, "embedded")
            report = io.StringIO()
            with redirect_stdout(report):
                verify(self.spark, output)
            self.assertEqual(json.loads(report.getvalue().splitlines()[0])["status"], "verified")
            with self.assertRaisesRegex(ValueError, "already exists"):
                run(self.spark, inputs=[facebook], bases=[str(root)], references=[None],
                    output=output, dataset_version="fixture-v1", preprocess_only=True)

    def test_failed_check_records_legacy_media_diagnostics(self):
        with tempfile.TemporaryDirectory(prefix="t29-check-") as tmp:
            root = Path(tmp)
            (root / "data/media").mkdir(parents=True)
            (root / "data/media/empty.jpg").touch()
            source = root / "posts.jsonl"
            source.write_text(
                json.dumps(post("tiki:1", media_path="data/media/missing.jpg")) + "\n"
                + json.dumps(post("tiki:1", media_path="data/media/empty.jpg")) + "\n{\n",
                encoding="utf-8",
            )
            manifest = root / "manifest.csv"
            with manifest.open("w", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerows([
                    ("path", "size"), ("__rows__", 3), ("data/media/missing.jpg", 5),
                    ("data/media/empty.jpg", 5),
                ])
            output = str(root / "run")
            summary = run(self.spark, inputs=[str(source)], bases=[str(root)], references=[str(manifest)],
                          output=output, dataset_version="check-v1", preprocess_only=True)
            self.assertEqual(summary["status"], "check_failed")
            check = self.spark.read.parquet(f"{output}/input_checks").first()
            self.assertFalse(check.passed)
            self.assertFalse(check.manifest_rows_match)
            self.assertEqual((check.invalid_rows, check.duplicate_post_ids), (1, 1))
            self.assertEqual((check.missing_media, check.empty_media), (1, 1))
            self.assertEqual((check.manifest_missing, check.manifest_size_mismatch), (1, 1))
            errors = self.spark.read.parquet(f"{output}/invalid_records")
            self.assertEqual(errors.first().line_number, 3)
            self.assertFalse((root / "run/posts").exists())

    def test_media_lists_are_checked_path_by_path(self):
        with tempfile.TemporaryDirectory(prefix="t29-list-") as tmp:
            root = Path(tmp)
            (root / "media").mkdir()
            (root / "media/a.jpg").write_bytes(b"x")
            url = "https://example.invalid/0988208550.mp4"
            source = jsonl(root / "posts.jsonl", [
                post("tiki:1", media_path=["media/a.jpg", url]),
                post("tiki:2", media_path=["media/a.jpg", "media/only-duplicate.jpg"]),
                post("tiki:3", "Viên uống bổ sung kẽm, đọc kỹ hướng dẫn trước khi dùng.", media_path="media\\a.jpg"),
                post("tiki:4", "Viên uống bổ sung canxi, đọc kỹ hướng dẫn trước khi dùng.", media_path=None),
            ])
            with redirect_stdout(io.StringIO()):
                summary = run(self.spark, inputs=[source], bases=[str(root)], references=[None], output=str(root / "run"),
                              dataset_version="list-v1", preprocess_only=True, allow_missing_media=True)
            self.assertEqual((summary["status"], json.loads(summary["decisions"])),
                             ("preprocessed", {"duplicate": 1, "kept": 3}))
            self.assertEqual(summary["duplicate_only_media"], 1)
            manifest = {r.media_path: r.media_status for r in
                        self.spark.read.parquet(str(root / "run/media_manifest")).collect()}
            self.assertEqual(manifest, {"media/a.jpg": "present", url: "external", "media/only-duplicate.jpg": "missing"})
            check = self.spark.read.parquet(str(root / "run/input_checks")).first()
            self.assertEqual((check.invalid_rows, check.referenced_media, check.missing_media), (0, 3, 1))
            stored = {r.post_id: r for r in self.spark.read.parquet(str(root / "run/posts")).collect()}
            self.assertEqual(json.loads(stored["tiki:1"].media_path), ["media/a.jpg", url])
            self.assertEqual(json.loads(stored["tiki:1"].record_json)["media_path"], ["media/a.jpg", url])
            self.assertEqual((stored["tiki:3"].media_path, stored["tiki:4"].media_path), ("media\\a.jpg", None))

    def test_all_out_of_scope_can_produce_empty_ranked_dataframe(self):
        with tempfile.TemporaryDirectory(prefix="t29-empty-") as tmp:
            source = jsonl(Path(tmp) / "posts.jsonl", [post("tiki:1", "Collagen")])
            ranked = deduplicate(scope_posts(read_inputs(self.spark, [source])))
            self.assertEqual(ranked.count(), 0)


if __name__ == "__main__":
    unittest.main()
