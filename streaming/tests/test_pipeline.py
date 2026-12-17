import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4


@unittest.skipUnless(os.environ.get("SE363_ENRICHED_E2E") == "1", "opt-in Kafka/Redis demo")
class EnrichedPipelineTests(unittest.TestCase):
    def setUp(self):
        from kafka.admin import KafkaAdminClient, NewTopic
        from streaming.dictionary import seed_snapshot
        from streaming.tests.test_parser import event_fixtures, to_event

        artifacts = os.environ.get("SE363_E2E_ARTIFACTS")
        self.root = Path(tempfile.mkdtemp(prefix="se363-enriched-", dir=artifacts) if artifacts else
                         self.enterContext(tempfile.TemporaryDirectory(prefix="se363-enriched-")))
        self.bootstrap = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
        self.topic = f"se363-enriched-{uuid4().hex[:12]}"
        self.source = self.root / "posts.jsonl"
        self.output = self.root / "parquet"
        self.checkpoint = self.root / "checkpoint"
        self.version = seed_snapshot(Path("streaming/dictionaries/demo.json"))
        with closing(KafkaAdminClient(bootstrap_servers=self.bootstrap)) as admin:
            admin.create_topics([NewTopic(self.topic, 1, 1)])
        feed, _, _ = event_fixtures()
        self.to_event = to_event
        # Post Events are written pre-adapted so the Producer forwards these exact bytes.
        self.records = [
            {**feed, "post_id": "facebook:demo-match", "post_text": "ＫＯ bỏ qua: giảm cân cấp tốc.", "like_count": 0},
            {**feed, "post_id": "facebook:demo-no-match", "post_text": "Thông tin cửa hàng hôm nay."},
            {**feed, "post_id": None, "post_text": "Fixture lỗi ID"},
        ]
        self.source.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in self.records),
                               encoding="utf-8")
        print(f"Demo topic={self.topic} dictionary={self.version}", flush=True)

    def cli(self, module, *args, expected_exit=0, expected_error=None):
        command = [sys.executable, "-B", "-m", module, *map(str, args)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=150)
        self.assertEqual(result.returncode, expected_exit, result.stdout + result.stderr)
        if expected_error is not None:
            self.assertRegex(result.stderr, expected_error)
        return result.stdout

    def publish(self, expected, *extra, skipped=0):
        result = self.cli("producer", "--input", self.source, "--topic", self.topic,
                          "--bootstrap-servers", self.bootstrap, *extra, expected_exit=2 if skipped else 0)
        self.assertIn(f"sent={expected} ", result)
        self.assertIn(f"skipped={skipped} ", result)
        print(result.strip(), flush=True)

    def consume(self, *extra):
        result = self.cli("streaming.pipeline", "--topic", self.topic, "--bootstrap-servers", self.bootstrap,
                          "--output", self.output, "--checkpoint", self.checkpoint, "--redis-version",
                          self.version, "--available-now", *extra)
        print(result.strip(), flush=True)
        return sum(int(rows) for rows in re.findall(r"^batch=\d+ rows=(\d+)$", result, re.MULTILINE))

    def test_phrase_match_no_match_invalid_and_restart(self):
        from streaming.job import local_session

        self.publish(3)
        self.assertEqual(self.consume(), 3)
        before = sorted(self.output.rglob("*.parquet"))
        self.assertTrue(before)
        self.assertEqual(self.consume(), 0)
        self.assertEqual(before, sorted(self.output.rglob("*.parquet")))
        spark = local_session(kafka=os.environ.get("SE363_SPARK_KAFKA_INTEGRATION") == "1")
        self.addCleanup(spark.stop)
        frame = spark.read.parquet(str(self.output))
        rows = list(frame.orderBy("offset").toLocalIterator())
        self.assertEqual([(r.offset, r.phrase_status) for r in rows], [(0, "success"), (1, "no_match"), (2, "skipped")])
        self.assertEqual(rows[0].event.post_text, self.records[0]["post_text"])
        self.assertEqual(rows[0].normalized_text, "KHÔNG bỏ qua: giảm cân cấp tốc.")
        match = rows[0].phrase_matches[0]
        self.assertEqual((match.phrase_id, match.text, match.start, match.end),
                         ("demo-fast-weight-loss", "giảm cân cấp tốc", 14, 30))
        self.assertEqual(rows[0].normalized_text[match.start:match.end], "giảm cân cấp tốc")
        self.assertEqual(rows[1].phrase_matches, [])
        self.assertEqual((rows[2].status, rows[2].error_field), ("invalid", "post_id"))
        self.assertEqual([bytes(row.raw_value) for row in rows], self.source.read_bytes().splitlines())
        self.assertTrue(all(row.topic == self.topic and row.partition == 0 for row in rows))
        self.assertEqual([row.dictionary_version for row in rows], [self.version] * 3)
        frame.select("offset", "status", "normalized_text", "phrase_status",
                     "phrase_matches", "dictionary_version").orderBy("offset").show(truncate=False)
        print(f"SPARK02_E2E_PASS rows=3 restart_new_files=0 raw_bytes_match=true artifacts={self.root}", flush=True)

    def test_ner_unconfigured_is_explicit_on_stream_and_restart(self):
        from streaming.job import local_session

        self.publish(3)
        self.assertEqual(self.consume("--ner"), 3)
        self.assertEqual(self.consume("--ner"), 0)
        spark = local_session(kafka=os.environ.get("SE363_SPARK_KAFKA_INTEGRATION") == "1")
        self.addCleanup(spark.stop)
        frame = spark.read.parquet(str(self.output))
        rows = list(frame.orderBy("offset").toLocalIterator())
        self.assertEqual([(r.offset, r.ner_status, r.ner_reason) for r in rows], [
            (0, "skipped", "model_unconfigured"),
            (1, "skipped", "model_unconfigured"),
            (2, "skipped", "invalid_or_empty"),
        ])
        self.assertTrue(all(row.entities is None and row.ner_model_version is None for row in rows))
        self.assertEqual([r.phrase_status for r in rows], ["success", "no_match", "skipped"])
        frame.select("offset", "phrase_status", "ner_status", "ner_reason", "entities").orderBy("offset").show()
        print("SPARK03_NO_MODEL_PIPELINE_PASS rows=3 inference_not_run", flush=True)

    def test_candidates_local_restart_append_and_producer_replay(self):
        from kafka import KafkaProducer
        from streaming.job import local_session

        rule = ("--candidate-rule", "streaming/dictionaries/demo-candidate-rule.json")
        video = [{"type": "video", "path": "fixtures/media/demo.mp4"}]
        self.records[0].update(content_type="text_video", media_items=video, comment_count=0, share_count=0)
        self.records[1] = self.to_event({"post_id": "facebook:demo-minimal", "post_text": "Thông tin cửa hàng hôm nay."})
        self.records.append({**self.to_event({"post_id": "facebook:demo-empty", "post_text": "x"}), "post_text": ""})
        malformed = b'{"post_id": "facebook:demo-broken", "post_text":'
        payloads = [json.dumps(row, ensure_ascii=False).encode("utf-8") for row in self.records]
        self.source.write_bytes(b"\n".join([*payloads[:2], malformed, *payloads[2:]]) + b"\n")
        self.publish(4, skipped=1)
        # The real Producer correctly skips malformed lines. Inject the same bytes
        # via a real Kafka client solely to verify Spark can quarantine them.
        with closing(KafkaProducer(bootstrap_servers=self.bootstrap)) as producer:
            producer.send(self.topic, value=malformed).get(timeout=15)
        self.assertEqual(self.consume(*rule), 5)
        before = sorted(self.output.rglob("*.parquet"))
        self.assertTrue(before)
        self.assertEqual(self.consume(*rule), 0)
        self.assertEqual(before, sorted(self.output.rglob("*.parquet")))

        appended = {**self.records[0], "post_id": "facebook:demo-append"}
        appended_payload = json.dumps(appended, ensure_ascii=False).encode("utf-8")
        with self.source.open("a", encoding="utf-8") as source:
            source.write(json.dumps(appended, ensure_ascii=False) + "\n")
        self.publish(1)
        self.assertEqual(self.consume(*rule), 1)
        self.publish(5, "--replay", skipped=1)
        self.assertEqual(self.consume(*rule), 5)
        spark = local_session(kafka=os.environ.get("SE363_SPARK_KAFKA_INTEGRATION") == "1")
        self.addCleanup(spark.stop)
        df = spark.read.parquet(str(self.output))
        rows = list(df.orderBy("offset").toLocalIterator())
        self.assertEqual([r.offset for r in rows], list(range(11)))
        routes = ["candidate", "not_candidate", "invalid", "invalid"]
        self.assertEqual([r.route for r in rows], [*routes, "invalid", "candidate", *routes, "candidate"])
        self.assertEqual([r.event.post_id for r in rows if r.is_candidate],
                         ["facebook:demo-match", "facebook:demo-append"] * 2)
        self.assertEqual([bytes(r.raw_value) for r in rows], [*payloads, malformed, appended_payload, *payloads, appended_payload])
        self.assertEqual(rows[4].error_reason, "malformed_json")
        self.assertEqual((rows[3].error_reason, rows[3].error_field), ("invalid_field_value", "post_text"))
        self.assertEqual([(m.type, m.path) for m in rows[0].event.media_items], [("video", "fixtures/media/demo.mp4")])
        self.assertEqual((rows[0].event.like_count, rows[0].event.comment_count, rows[0].event.share_count), (0, 0, 0))
        self.assertIsNone(rows[1].event.platform)
        self.assertEqual(rows[1].event.media_items, [])
        self.assertEqual(rows[0].event.post_text, self.records[0]["post_text"])
        self.assertEqual(rows[0].phrase_matches[0].text, "giảm cân cấp tốc")
        self.assertEqual(rows[0].ner_reason, "model_unconfigured")
        self.assertIsNone(rows[0].entities)
        self.assertTrue(all(r.topic == self.topic and r.partition == 0 for r in rows))
        df.select("event.post_id", "event.post_text", "normalized_text", "phrase_matches", "ner_status",
                  "entities", "is_candidate", "candidate_reason", "topic", "partition", "offset",
                  "route").orderBy("offset").show(truncate=False, vertical=True)
        print(f"SPARK04_LOCAL_E2E_PASS initial=5 restart=0 append=1 replay=5 total=11 candidate=4 output={self.output}", flush=True)

    @unittest.skipUnless(os.environ.get("SE363_MINIO_INTEGRATION") == "1", "opt-in real MinIO")
    def test_minio_readback_and_restart(self):
        import boto3
        from botocore.config import Config

        from streaming.job import local_session
        from streaming.s3a import configure_s3a, minio_settings, test_bucket

        bucket = os.environ["VIETREGGUARD_MINIO_TEST_BUCKET"]
        test_bucket(bucket)
        self.output = f"s3a://{bucket}/{self.topic}"
        rule = ("--candidate-rule", "streaming/dictionaries/demo-candidate-rule.json")
        video = [{"type": "video", "path": "fixtures/media/demo.mp4"}]
        self.records[0].update(content_type="text_video", media_items=video, comment_count=0, share_count=0)
        payloads = [json.dumps(row, ensure_ascii=False).encode("utf-8") for row in self.records]
        self.source.write_bytes(b"\n".join(payloads) + b"\n")
        self.publish(3)
        self.assertEqual(self.consume(*rule), 3)
        settings = minio_settings()
        with closing(boto3.client("s3", endpoint_url=settings["fs.s3a.endpoint"],
                                  region_name=settings["fs.s3a.endpoint.region"],
                                  config=Config(s3={"addressing_style": "path"}))) as client:
            def parquet_keys():
                keys = client.list_objects_v2(Bucket=bucket, Prefix=f"{self.topic}/").get("Contents", [])
                return {item["Key"] for item in keys if item["Key"].endswith(".parquet")}

            before = parquet_keys()
            self.assertTrue(before)
            self.assertEqual(self.consume(*rule), 0)
            self.assertEqual(parquet_keys(), before)

        appended = json.dumps({**self.records[0], "post_id": "facebook:minio-append"}, ensure_ascii=False).encode()
        with self.source.open("ab") as source:
            source.write(appended + b"\n")
        self.publish(1)
        self.assertEqual(self.consume(*rule), 1)
        self.publish(4, "--replay")
        self.assertEqual(self.consume(*rule), 4)
        spark = local_session(kafka=os.environ.get("SE363_SPARK_KAFKA_INTEGRATION") == "1", s3a=True)
        self.addCleanup(spark.stop)
        configure_s3a(spark, settings)
        df = spark.read.parquet(self.output)
        expected_types = {
            "raw_value": "binary",
            "key": "binary",
            "offset": "bigint",
            "phrase_matches": "array<struct<phrase_id:string,text:string,start:int,end:int>>",
            "entities": "array<struct<type:string,text:string,start:int,end:int,score:double>>",
            "is_candidate": "boolean",
            "route": "string",
        }
        for field, expected in expected_types.items():
            self.assertEqual(df.schema[field].dataType.simpleString(), expected, field)
        rows = df.orderBy("offset").collect()
        self.assertEqual([r.offset for r in rows], list(range(8)))
        self.assertEqual([r.route for r in rows], ["candidate", "not_candidate", "invalid", "candidate"] * 2)
        self.assertTrue(all(r.topic == self.topic and r.partition == 0 for r in rows))
        self.assertEqual(rows[0].event.post_id, "facebook:demo-match")
        self.assertEqual(bytes(rows[0].key), b"facebook:demo-match")
        self.assertEqual(rows[0].event.post_text, self.records[0]["post_text"])
        self.assertEqual(rows[0].event.media_items[0].path, "fixtures/media/demo.mp4")
        self.assertEqual((rows[0].event.like_count, rows[0].event.comment_count, rows[0].event.share_count), (0, 0, 0))
        self.assertEqual(rows[0].normalized_text, "KHÔNG bỏ qua: giảm cân cấp tốc.")
        self.assertEqual(rows[0].phrase_matches[0].text, "giảm cân cấp tốc")
        self.assertEqual((rows[0].ner_status, rows[0].ner_reason), ("skipped", "model_unconfigured"))
        self.assertTrue(all(row.entities is None and row.ner_model_version is None for row in rows))
        self.assertEqual(rows[0].dictionary_version, self.version)
        self.assertEqual(rows[0].candidate_rule_version, "demo-provisional-v1")
        self.assertEqual([bytes(row.raw_value) for row in rows], [*payloads, appended] * 2)
        print(f"SPARK04_MINIO_E2E_PASS initial=3 restart=0 append=1 replay=4 rows=8 "
              f"candidate=4 output={self.output} checkpoint={self.checkpoint}", flush=True)
        print(f"SPARK04_MINIO_SCHEMA {df.schema.simpleString()}", flush=True)

    @unittest.skipUnless(os.environ.get("SE363_MINIO_INTEGRATION") == "1", "opt-in real S3A")
    def test_minio_unreachable_does_not_commit_offsets(self):
        bucket = os.environ["VIETREGGUARD_MINIO_TEST_BUCKET"]
        self.publish(3)
        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", 0))
            port = reserved.getsockname()[1]
        # Release the port so the kernel rejects connections rather than silently
        # dropping SYN packets on a bound, non-listening socket on macOS.
        with patch.dict(os.environ, {"VIETREGGUARD_MINIO_ENDPOINT": f"http://127.0.0.1:{port}"}):
            result = self.cli("streaming.pipeline", "--topic", self.topic, "--bootstrap-servers", self.bootstrap,
                              "--output", f"s3a://{bucket}/{self.topic}", "--checkpoint", self.checkpoint,
                              "--redis-version", self.version, "--available-now", expected_exit=1,
                              expected_error=r"Connection refused|Unable to execute HTTP request")
        self.assertNotIn("batch=", result)
        self.assertFalse((self.checkpoint / "commits").exists())
        self.assertFalse((self.checkpoint / "offsets").exists())
        self.assertFalse((self.checkpoint / "vietregguard-pipeline.json").exists())
        print("SPARK04_MINIO_UNREACHABLE_PASS offsets_committed=0", flush=True)
