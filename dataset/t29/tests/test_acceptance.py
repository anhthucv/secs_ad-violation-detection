"""T29 acceptance on crawler-shaped fixtures with fake PII. Vectors are stubs, never model output."""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from crawler.crawl_posts import to_record
from crawler.tiki_crawler.schema import ProductDetail
from dataset.t29 import job
from dataset.t29.embedding import DIMENSION, check_model, model_version
from dataset.t29.rules import UNKNOWN_SOURCE, anonymized_record, source_of
from dataset.t29.verify import verify
from streaming.job import local_session

ROOT = Path(__file__).resolve().parents[3]
REVISION = "0" * 40
PHONE, EMAIL, ZALO = "0912 345 678", "lien.he@example.invalid", "https://zalo.me/g/giadinh"
PII = (PHONE, EMAIL, "zalo.me/g/giadinh")
CONTACT = f"Viên uống collagen hỗ trợ làm đẹp da. Gọi {PHONE}, {EMAIL}, {ZALO}"
PLAIN = "Kem trị nám hiệu quả cho phụ nữ sau sinh, dùng mỗi tối"
EVASIVE = "Kem tr.ị n.á.m hiệu quả cho phụ nữ sau sinh, dùng mỗi tối"


def facebook(number, text, crawler="FacebookAds", **fields):
    info = {"id": str(number), "extractor_key": crawler, "description": text,
            "webpage_url": f"https://www.facebook.com/ads/library/?id={number}"}
    return {**to_record(info), **fields}


def tiki(number, title, description="", **fields):
    product = ProductDetail(product_id=str(number), spid=None, title=title, description=description,
                            url=f"https://tiki.vn/product-p{number}.html")
    return {**product.to_post("lam_dep", search_keyword="kem"), **fields}


def fixtures():
    fb = [
        facebook(1, CONTACT, claim_text=f"Gọi {PHONE}", evidence_excerpt=EMAIL, extra={"note": [ZALO]}),
        facebook(2, "  " + CONTACT.upper().replace(" ", "\n") + " ", crawler="Facebook"),  # same source, other crawler
        facebook(3, PLAIN), facebook(4, EVASIVE),
        facebook(5, ""), facebook(6, "Kem", crawler="Facebook"), facebook(7, "Áo khoác vải dù màu xanh đi dạo cuối tuần cùng bạn"),
        facebook(8, PLAIN + " bản một"), facebook(8, PLAIN + " bản hai"),
    ]
    shop = [
        tiki(1, PLAIN), tiki(2, PLAIN), tiki(3, EVASIVE), tiki(4, "Serum", "Serum dưỡng trắng da chứa niacinamide 10%"),
        tiki(5, "Serum"),
        # Not produced by the crawlers (they prefix IDs): proves the key is (source, post_id).
        tiki(6, PLAIN + " bản sàn", post_id="facebookads:8"),
    ]
    return fb, shop


def write(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return str(path)


def stub_encoder():
    """A local class, so Spark ships it to workers by value."""
    class Encoder:
        """Test-only stub. A raw-PII input fails the Spark job."""

        def __init__(self, path, device):
            with open(path, "a", encoding="utf-8") as log:
                log.write("load\n")

        def encode(self, texts, batch_size):
            assert len(texts) <= batch_size
            assert not any(secret.lower() in " ".join(text.lower().split()) for text in texts for secret in PII)
            return [[1.0] + [0.0] * (DIMENSION - 1) for _ in texts]

    return Encoder


def legacy(folder, rows):
    """Run the four original scripts on one source."""
    raw = folder / "data/raw"
    raw.mkdir(parents=True)
    write(raw / "posts.jsonl", rows)
    env = {**os.environ, "PYTHONPATH": str(ROOT / "crawler"), "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
    for name, *args in (
        ("1_check_data.py", "data/raw/posts.jsonl", "--base", "."), ("2_filter_scope.py", "data/raw/posts.jsonl"),
        ("3_dedup.py", "data/processed/posts.scoped.jsonl"), ("4_anonymize.py", "data/processed/posts.scoped.dedup.jsonl"),
    ):
        subprocess.run([sys.executable, str(ROOT / "dataset/scripts" / name), *args],
                       cwd=folder, env=env, check=True, capture_output=True)

    def load(name):
        return [json.loads(line) for line in (folder / "data/processed" / name).read_text(encoding="utf-8").splitlines()]
    return tuple(map(load, ("posts.rejected.jsonl", "posts.scoped.duplicates.jsonl", "posts.scoped.dedup.anon.jsonl")))


class SparkCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = local_session()
        cls.spark.sparkContext.setLogLevel("ERROR")
        tmp = tempfile.TemporaryDirectory(prefix="t29-acceptance-")
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        (cls.root / "base").mkdir()
        cls.fb, cls.shop = fixtures()
        cls.inputs = [write(cls.root / "fb.jsonl", cls.fb), write(cls.root / "shop.jsonl", cls.shop)]


class EndToEndTests(SparkCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.output = str(cls.root / "run")
        with contextlib.redirect_stdout(io.StringIO()) as log:
            cls.summary = cls.execute(cls.output)
        cls.log = log.getvalue()

    @classmethod
    def execute(cls, output):
        return job.run(cls.spark, inputs=cls.inputs, bases=[str(cls.root / "base")] * 2, references=[None] * 2,
                       output=output, dataset_version="fixture-v1", model_path=str(cls.root / "loads"),
                       revision=REVISION, batch_size=2, encoder_factory=stub_encoder())

    def read(self, table):
        return self.spark.read.parquet(f"{self.output}/{table}")

    def test_matches_original_scripts_per_source(self):
        decisions, posts = self.read("decisions").collect(), self.read("posts").collect()
        for index, rows in enumerate((self.fb, self.shop)):
            with self.subTest(source=index):
                rejected, duplicates, anonymized = legacy(self.root / f"legacy{index}", rows)
                mine = sorted((r for r in decisions if r.input_index == index), key=lambda r: r.line_number)
                self.assertEqual([(r.post_id, r.reject_reason) for r in mine if r.status == "rejected"],
                                 [(r["post_id"], r["reject_reason"]) for r in rejected])
                self.assertEqual([(r.post_id, r.dup_of) for r in mine if r.status == "duplicate"],
                                 [(r["post_id"], r["dup_of"]) for r in duplicates])
                kept = sorted((r for r in posts if r.input_index == index), key=lambda r: r.line_number)
                self.assertEqual([(r.post_id, r.post_text, r.product_category) for r in kept],
                                 [(r["post_id"], r["post_text"], r["product_category"]) for r in anonymized])

    def test_dedup_boundaries_and_ids(self):
        status = {(r.input_index, r.line_number): r.status for r in self.read("decisions").collect()}
        self.assertEqual((status[0, 1], status[0, 2]), ("kept", "duplicate"))
        self.assertEqual((status[0, 3], status[1, 1], status[1, 2]), ("kept", "kept", "duplicate"))
        self.assertEqual((status[0, 4], status[1, 3]), ("kept", "kept"))
        self.assertEqual((self.summary["cross_source_duplicate_groups"], self.summary["cross_source_duplicate_rows"]), (2, 4))
        shared = self.read("posts").where("post_id = 'facebookads:8'").collect()
        self.assertEqual(sorted(r.source for r in shared), ["facebook", "facebook", "tiki"])
        self.assertEqual([tuple(r) for r in self.read("id_conflicts").collect()], [("facebook", "facebookads:8", 2, 2)])

    def test_manual_statistics(self):
        self.assertEqual({tuple(r) for r in self.read("source_statistics").collect()},
                         {
            ("source", "facebook", 9, 9, 6, 5), ("source", "tiki", 6, 6, 5, 4), ("group", "ecommerce", 6, 6, 5, 4),
            ("platform", "facebookads", 7, 7, 5, 5), ("platform", "facebook", 2, 2, 1, 0),
            ("platform", "tiki", 6, 6, 5, 4)})
        self.assertEqual({tuple(r) for r in self.read("removal_reasons").collect()}, {
            ("facebook", "facebookads", "rong_khong_media", 1), ("facebook", "facebook", "qua_ngan", 1),
            ("facebook", "facebookads", "ngoai_tu_vung_pham_vi", 1), ("facebook", "facebook", "duplicate", 1),
            ("tiki", "tiki", "qua_ngan", 1), ("tiki", "tiki", "duplicate", 1)})

    def test_parquet_contract_and_no_pii(self):
        posts = self.read("posts").collect()
        self.assertEqual(len(posts), 9)
        for row in posts:
            self.assertEqual(len(row.embedding), 1024)
            self.assertTrue(row.post_id and row.source)
            self.assertEqual((row.dataset_version, row.model_version), ("fixture-v1", f"BAAI/bge-m3@{REVISION}"))
        for table in json.loads(self.summary["tables"]):
            content = " ".join(json.dumps(r.asDict(), ensure_ascii=False, default=str) for r in self.read(table).collect())
            for secret in PII:
                self.assertNotIn(secret.lower(), content.lower(), table)
        for secret in PII:
            self.assertNotIn(secret, self.log)
        self.assertEqual((self.root / "loads").read_text(encoding="utf-8"), "load\n")
        with contextlib.redirect_stdout(io.StringIO()):
            verify(self.spark, self.output)

    def test_existing_dataset_is_not_overwritten(self):
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.execute(self.output)
        self.assertEqual(self.read("posts").count(), 9)


class DedupTests(SparkCase):
    def test_missing_media_is_reported_and_no_post_is_dropped(self):
        rows = [facebook(1, PLAIN, media_path="data\\media\\có.jpg"),
                facebook(2, EVASIVE, media_path="data\\media\\thiếu.jpg")]
        base = self.root / "media-base"
        (base / "data/media").mkdir(parents=True)
        (base / "data/media/có.jpg").write_bytes(b"x")
        options = {"inputs": [write(self.root / "media.jsonl", rows)], "bases": [str(base)], "references": [None],
                   "dataset_version": "fixture-v1", "preprocess_only": True}
        with contextlib.redirect_stdout(io.StringIO()):
            strict = job.run(self.spark, output=str(self.root / "strict"), **options)
            relaxed = job.run(self.spark, output=str(self.root / "relaxed"), allow_missing_media=True, **options)
        self.assertEqual((strict["status"], relaxed["status"]), ("check_failed", "preprocessed"))
        self.assertEqual(json.loads(relaxed["decisions"]), {"kept": 2})
        manifest = self.spark.read.parquet(str(self.root / "relaxed/media_manifest")).collect()
        self.assertEqual({r.media_path: r.media_status for r in manifest},
                         {"data/media/có.jpg": "present", "data/media/thiếu.jpg": "missing"})
        self.assertEqual(self.spark.read.parquet(str(self.root / "relaxed/input_checks")).first().missing_media, 1)

    def test_same_rows_for_any_partitioning(self):
        scoped = job.scope_posts(job.read_inputs(self.spark, self.inputs)).cache()
        self.addCleanup(scoped.unpersist)
        results = []
        try:
            for partitions in (1, 2, 7):
                self.spark.conf.set("spark.sql.shuffle.partitions", str(partitions))
                shuffled = scoped.repartition(partitions, "post_text").orderBy("post_text", ascending=partitions == 2)
                rows = job.decisions_for(scoped, job.deduplicate(shuffled)).collect()
                results.append(sorted((r.input_index, r.line_number, r.status, r.dup_of or "") for r in rows))
        finally:
            self.spark.conf.set("spark.sql.shuffle.partitions", "2")
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0], results[2])

    def test_empty_short_and_exact_example_pair(self):
        texts = ["", "  ", "\u200b", "a", "Kem tr.ị n.á.m hiệu quả", "Kem trị nám hiệu quả"]
        path = write(self.root / "short.jsonl", [facebook(i, text) for i, text in enumerate(texts)])
        # Bypass scope on purpose: it would drop these before MinHash sees them.
        rows = self.spark.createDataFrame(
            [(0, i, f"p{i}", "facebook", text, None) for i, text in enumerate(texts)],
            "input_index int, line_number long, post_id string, source string, post_text string, reject_reason string")
        status = {r.line_number: r.status for r in job.deduplicate(rows).collect()}
        self.assertEqual(status, {0: "kept", 1: "duplicate", 2: "kept", 3: "kept", 4: "kept", 5: "kept"})
        scoped = job.scope_posts(job.read_inputs(self.spark, [path])).collect()
        self.assertEqual(len(scoped), len(texts))
        self.assertTrue(all(r.reject_reason for r in scoped))


class ContractTests(unittest.TestCase):
    def test_source_and_masking(self):
        self.assertEqual([source_of(p) for p in ("facebook", "facebookads", "tiki", "Shopee", "youtube", None, " ")],
                         ["facebook", "facebook", "tiki", "shopee", "youtube", UNKNOWN_SOURCE, UNKNOWN_SOURCE])
        record = {"post_id": "facebook:84123456789", "post_url": "https://facebook.com/84123456789",
                  "post_text": CONTACT, "claim_text": PHONE, "extra": {"deep": [EMAIL]}}
        payload, *counts = anonymized_record(json.dumps(record), "lam_dep")[:4]
        self.assertEqual(counts, [1, 1, 1])
        masked = json.loads(payload)
        self.assertEqual((masked["claim_text"], masked["extra"]), ("[SĐT]", {"deep": ["[EMAIL]"]}))
        self.assertEqual((masked["post_id"], masked["post_url"]), (record["post_id"], record["post_url"]))

    def test_model_must_be_real_and_traceable(self):
        for name in ("latest", "main", "", None):
            with self.assertRaisesRegex(ValueError, "commit hash"):
                model_version(name)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "weights"):
                check_model(tmp, REVISION)
            snapshot = Path(tmp) / "snapshots" / ("1" * 40)
            snapshot.mkdir(parents=True)
            (snapshot / "config.json").touch()
            (snapshot / "pytorch_model.bin").touch()
            with mock.patch("dataset.t29.embedding.find_spec", return_value=object()):
                with self.assertRaisesRegex(ValueError, "differs"):
                    check_model(snapshot, REVISION)
                self.assertTrue(check_model(snapshot, "1" * 40))
            with mock.patch("dataset.t29.embedding.find_spec", return_value=None):
                with self.assertRaisesRegex(ValueError, "missing packages"):
                    check_model(snapshot, "1" * 40)

    def cli(self, output, environment, *extra):
        errors = io.StringIO()
        with mock.patch.dict(os.environ, environment), mock.patch.object(job, "local_session") as session, \
                mock.patch.object(job, "configure_s3a") as configure, \
                mock.patch.object(job, "run", return_value={"status": "preprocessed"}) as run, \
                contextlib.redirect_stderr(errors):
            for name in ("VIETREGGUARD_MINIO_ENDPOINT", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
                if name not in environment:
                    os.environ.pop(name, None)
            try:
                code = job.main(["--input", "x.jsonl", "--output", output, "--dataset-version", "v1",
                                 *(extra or ["--preprocess-only"])])
            except SystemExit as exc:
                code = exc.code
        return code, errors.getvalue(), session, configure, run

    def test_minio_environment(self):
        full = {"VIETREGGUARD_MINIO_ENDPOINT": "http://127.0.0.1:9000", "AWS_ACCESS_KEY_ID": "fake-id",
                "AWS_SECRET_ACCESS_KEY": "fake-secret"}
        for name in full:
            partial = {key: value for key, value in full.items() if key != name}
            code, error, session, *_ = self.cli("s3a://t29-test/run", partial)
            self.assertEqual(code, 2)
            self.assertIn(f"variables: {name}\n", error)
            self.assertNotIn("fake-", error)
            session.assert_not_called()
        code, _, session, configure, run = self.cli("s3a://t29-test/run", full)
        self.assertEqual(code, 0)
        session.assert_called_once_with(s3a=True)
        self.assertEqual(configure.call_args.args[1]["fs.s3a.endpoint"], full["VIETREGGUARD_MINIO_ENDPOINT"])
        self.assertEqual(run.call_args.kwargs["output"], "s3a://t29-test/run")
        code, error, *_ = self.cli("s3a://posts-media/run", full)
        self.assertEqual(code, 2)
        self.assertIn("posts-media", error)

    def test_full_job_without_model_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, error, session, *_ = self.cli(tmp + "/run", {}, "--model-path", tmp, "--model-revision", REVISION)
        self.assertEqual(code, 2)
        self.assertIn("weights", error)
        session.assert_not_called()


if __name__ == "__main__":
    unittest.main()
