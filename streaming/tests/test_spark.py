import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from streaming.tests.test_parser import event_fixtures, to_event


HAS_PYSPARK = importlib.util.find_spec("pyspark") is not None
KAFKA_INTEGRATION = os.environ.get("SE363_SPARK_KAFKA_INTEGRATION") == "1"

if HAS_PYSPARK:
    from streaming.job import local_session, parse_messages, start_query


def encode(record):
    return json.dumps(record, ensure_ascii=False).encode("utf-8")


@unittest.skipUnless(HAS_PYSPARK, "install streaming/requirements.txt")
class SparkDataFrameTests(unittest.TestCase):
    def test_classifies_and_preserves_metadata(self):
        spark = local_session()
        self.addCleanup(spark.stop)
        _, _, youtube = event_fixtures()
        valid = encode(youtube)
        invalid = encode({**youtube, "post_id": None})
        timestamp = datetime(2026, 12, 4, tzinfo=timezone.utc)
        messages = spark.createDataFrame(
            [
                ("fixture", 0, 7, timestamp, 0, b"youtube:a", valid),
                ("fixture", 0, 8, timestamp, 0, None, invalid),
                ("fixture", 0, 9, timestamp, 0, None, b"\xff"),
                ("fixture", 0, 10, timestamp, 0, None, None),
                ("fixture", 0, 11, timestamp, 0, b"youtube:a", encode({**youtube, "like_count": 2**63})),
                ("fixture", 0, 12, timestamp, 0, None, encode({**youtube, "post_text": "@"}).replace(b'"@"', br'"\ud800"')),
                ("fixture", 0, 13, timestamp, 0, None, encode({**youtube, "label": None})),
            ],
            "topic string, partition int, offset long, timestamp timestamp, "
            "timestampType int, key binary, value binary",
        )
        parsed = parse_messages(messages)
        good = parsed.where("status = 'valid'").first()
        self.assertEqual((good.topic, good.partition, good.offset), ("fixture", 0, 7))
        self.assertEqual(good.timestampType, 0)
        self.assertIsNotNone(good.timestamp)
        self.assertEqual(bytes(good.key), b"youtube:a")
        self.assertEqual(bytes(good.raw_value), valid)
        self.assertEqual(good.event.post_text, youtube["post_text"])
        self.assertEqual((good.event.replay_run_id, good.event.content_type), ("run-test", "text"))
        self.assertEqual(good.event.media_items, [])
        self.assertIsNone(good.event.like_count)

        rejected = {row.offset: row for row in parsed.where("status = 'invalid'").toLocalIterator()}
        self.assertEqual(
            {offset: (row.error_reason, row.error_field) for offset, row in rejected.items()},
            {
                8: ("invalid_field_type", "post_id"),
                9: ("invalid_utf8", None),
                10: ("null_kafka_value", None),
                11: ("integer_out_of_range", "like_count"),
                12: ("invalid_unicode", "post_text"),
                13: ("forbidden_field", "label"),
            },
        )
        self.assertEqual(bytes(rejected[8].raw_value), invalid)
        self.assertIsNone(rejected[8].event)


@unittest.skipUnless(HAS_PYSPARK and KAFKA_INTEGRATION, "enable SE363_SPARK_KAFKA_INTEGRATION=1")
class KafkaRecoveryTests(unittest.TestCase):
    def test_producer_to_spark_restart_and_replay(self):
        from kafka import KafkaProducer
        from kafka.admin import KafkaAdminClient, NewTopic

        bootstrap = os.environ.get("KAFKA_BOOTSTRAP_SERVERS") or "localhost:9092"
        topic = f"se363-spark01-test-{uuid4().hex[:12]}"
        with closing(KafkaAdminClient(bootstrap_servers=bootstrap)) as admin:
            admin.create_topics([NewTopic(topic, num_partitions=1, replication_factor=1)])

        artifacts = os.environ.get("SE363_E2E_ARTIFACTS")
        work = Path(tempfile.mkdtemp(prefix="se363-spark01-test-", dir=artifacts) if artifacts else
                    self.enterContext(tempfile.TemporaryDirectory(prefix="se363-spark01-test-")))
        source, output, checkpoint = work / "fixture.jsonl", work / "output", work / "checkpoint"
        feed, ad, youtube = event_fixtures()
        first = [encode(feed), encode({**feed, "post_id": None}), encode(youtube)]
        source.write_bytes(b"\n".join(first) + b"\n")
        command = [
            sys.executable, "-B", "-m", "producer", "--input", str(source),
            "--bootstrap-servers", bootstrap, "--topic", topic,
        ]

        def publish(expected, *flags):
            result = subprocess.run([*command, *flags], capture_output=True, text=True, timeout=90)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f"sent={expected} ", result.stdout)

        publish(3)
        spark = local_session(kafka=True)
        self.addCleanup(spark.stop)

        def consume():
            query = start_query(
                spark, bootstrap_servers=bootstrap, topic=topic, output=output,
                checkpoint=checkpoint, max_offsets_per_trigger=2, available_now=True,
            )
            try:
                self.assertTrue(query.awaitTermination(120), "Spark query timed out")
                return sum(batch["numInputRows"] for batch in query.recentProgress)
            finally:
                if query.isActive:
                    query.stop()

        def read_output(expected_values, expected_statuses):
            rows = list(spark.read.parquet(str(output)).orderBy("offset").toLocalIterator())
            self.assertEqual([row.offset for row in rows], list(range(len(expected_values))))
            self.assertEqual([row.status for row in rows], expected_statuses)
            self.assertEqual([bytes(row.raw_value) for row in rows], expected_values)
            for row, payload in zip(rows, expected_values):
                post_id = json.loads(payload)["post_id"]
                self.assertEqual(row.key, post_id.encode("utf-8") if post_id else None)
                self.assertEqual((row.topic, row.partition), (topic, 0))
                self.assertIsNotNone(row.timestamp)
                if post_id:
                    self.assertEqual(row.event.post_id, post_id)
                else:
                    self.assertEqual((row.error_reason, row.error_field), ("invalid_field_type", "post_id"))
            return rows

        statuses = ["valid", "invalid", "valid"]
        self.assertEqual(consume(), 3)
        read_output(first, statuses)
        self.assertEqual(consume(), 0)
        read_output(first, statuses)

        appended = encode({**ad, "publisher_name": "Pharma360"})
        with source.open("ab") as fixture:
            fixture.write(appended + b"\n")
        publish(1)
        self.assertEqual(consume(), 1)
        rows = read_output([*first, appended], [*statuses, "valid"])
        self.assertEqual(rows[-1].event.publisher_name, "Pharma360")

        publish(4, "--replay")
        self.assertEqual(consume(), 4)
        read_output([*first, appended] * 2, [*statuses, "valid"] * 2)

        query = start_query(spark, bootstrap_servers=bootstrap, topic=topic,
                            output=output, checkpoint=checkpoint)
        try:
            query.processAllAvailable()
            self.assertTrue(query.isActive)
            read_output([*first, appended] * 2, [*statuses, "valid"] * 2)
            live = encode({**to_event({"post_id": "facebook:live", "post_text": "x"}, 9), "like_count": 0})
            with source.open("ab") as fixture:
                fixture.write(live + b"\n")
            publish(1)
            malformed = b'{"post_id":'
            # The JSONL producer skips malformed lines. Send this payload directly
            # to verify that Spark handles malformed Kafka records from other clients.
            with closing(KafkaProducer(bootstrap_servers=bootstrap)) as producer:
                producer.send(topic, key=b"malformed", value=malformed).get(timeout=15)
            query.processAllAvailable()
            self.assertTrue(query.isActive)
            rows = spark.read.parquet(str(output)).orderBy("offset").collect()
            self.assertEqual([row.offset for row in rows], list(range(10)))
            self.assertEqual([bytes(row.raw_value) for row in rows], [*first, appended] * 2 + [live, malformed])
            good, bad = rows[-2:]
            self.assertEqual((good.status, good.key), ("valid", b"facebook:live"))
            self.assertEqual((good.event.post_text, good.event.like_count), ("x", 0))
            self.assertEqual(good.event.media_items, [])
            self.assertIsNone(good.event.platform)
            self.assertEqual((bad.status, bad.key, bad.error_reason), ("invalid", b"malformed", "malformed_json"))
            self.assertTrue(all((row.topic, row.partition) == (topic, 0) for row in (good, bad)))
        finally:
            query.stop()

        print(
            f"Kafka evidence topic={topic} partition=0 "
            "initial_offsets=0,1,2 initial_valid=2 initial_invalid=1 "
            "restart_new=0 append_offset=3 replay_offsets=4,5,6,7 "
            f"live_offsets=8,9 total_valid=7 total_invalid=3 artifacts={work}",
            flush=True,
        )
