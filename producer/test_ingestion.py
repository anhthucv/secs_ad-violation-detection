import fcntl
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from producer import __main__ as cli
from producer import ingestion


FIRST = '{"post_id":"fb:1", "post_text":"Tiếng Việt","likes":0,"media_path":null,"label":null}\n'.encode()
SECOND = b'{"post_id":null,"media_path":"data/media/a.jpg","extra":[1, null]}\n'
THIRD = b'{"post_id":"fb:3"}\n'


class FakeKafka:
    def __init__(self, errors=()):
        self.errors = iter(errors)
        self.attempts = []

    def send(self, topic, *, value, key):
        self.attempts.append((topic, key, value))
        error = next(self.errors, None)
        return Mock(get=Mock(side_effect=error))

    def close(self, timeout):
        pass


class IngestionTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.source = Path(temp) / "posts.jsonl"
        self.checkpoint = Path(temp) / "posts.jsonl.kafka-checkpoint.json"

    def run_cli(self, *flags, kafka=None, connection_error=None):
        output = io.StringIO()
        with (redirect_stdout(output),
              patch.object(ingestion, "create_client", return_value=kafka, side_effect=connection_error) as connect):
            status = cli.main(["--input", str(self.source), "--bootstrap-servers", "localhost:9092", *flags])
        counts = {key: int(value) for key, value in (part.split("=") for part in output.getvalue().split())}
        return status, counts, connect.call_count

    def checkpoint_offset(self):
        return json.loads(self.checkpoint.read_text())["offset"]

    def test_publishes_original_bytes_and_skips_bad_lines(self):
        self.source.write_bytes(FIRST + b'{bad}\n[]\n{"bad":NaN}\n\n' + SECOND)
        kafka = FakeKafka()
        with self.assertLogs(ingestion.LOGGER, level="WARNING") as logs:
            status, counts, _ = self.run_cli(kafka=kafka)
        self.assertEqual((status, counts["read"], counts["sent"], counts["skipped"]), (2, 6, 2, 4))
        self.assertEqual(len(logs.records), 4)
        self.assertEqual(kafka.attempts, [
            ("posts.raw", b"fb:1", FIRST[:-1]), ("posts.raw", None, SECOND[:-1]),
        ])
        self.assertEqual(self.checkpoint_offset(), self.source.stat().st_size)

    def test_dry_run_validates_without_kafka_or_state(self):
        self.source.write_bytes(FIRST + b"123\n" + SECOND)
        with self.assertLogs(ingestion.LOGGER, level="WARNING"):
            status, counts, connections = self.run_cli("--dry-run")
        self.assertEqual((status, counts["valid"], counts["sent"], connections), (2, 2, 0, 0))
        self.assertEqual(list(self.source.parent.iterdir()), [self.source])

    def test_empty_file(self):
        self.source.touch()
        status, counts, connections = self.run_cli()
        self.assertEqual(status, 0)
        self.assertFalse(any(counts.values()))
        self.assertEqual(connections, 0)
        self.assertFalse(self.checkpoint.exists())

    def test_connection_error_keeps_checkpoint_absent(self):
        self.source.write_bytes(FIRST)
        with self.assertLogs(cli.LOGGER, level="ERROR") as logs:
            status, counts, _ = self.run_cli(connection_error=OSError("connection refused"))
        self.assertIn("connection refused", logs.output[0])
        self.assertEqual((status, counts["sent"], counts["failed"]), (1, 0, 1))
        self.assertFalse(self.checkpoint.exists())

    def test_delivery_error_retries_from_last_ack_on_next_run(self):
        self.source.write_bytes(FIRST + SECOND + THIRD)
        failed = FakeKafka([None, TimeoutError("delivery timed out")])
        with self.assertLogs(cli.LOGGER, level="ERROR"):
            status, counts, _ = self.run_cli(kafka=failed)
        self.assertEqual((status, counts["sent"], counts["failed"]), (1, 1, 1))
        self.assertEqual(len(failed.attempts), 2)
        self.assertEqual(self.checkpoint_offset(), len(FIRST))
        recovered = FakeKafka()
        self.assertEqual(self.run_cli(kafka=recovered)[0], 0)
        self.assertEqual([record[2] for record in recovered.attempts], [SECOND[:-1], THIRD[:-1]])

    def test_resume_append_and_explicit_replay(self):
        self.source.write_bytes(FIRST)
        self.assertEqual(self.run_cli(kafka=FakeKafka())[0], 0)
        status, counts, connections = self.run_cli()
        self.assertEqual((status, counts["read"], connections), (0, 0, 0))
        with self.source.open("ab") as source:
            source.write(SECOND)
        appended = FakeKafka()
        self.assertEqual(self.run_cli(kafka=appended)[0], 0)
        self.assertEqual([record[2] for record in appended.attempts], [SECOND[:-1]])
        replayed = FakeKafka()
        self.assertEqual(self.run_cli("--replay", kafka=replayed)[0], 0)
        self.assertEqual([record[2] for record in replayed.attempts], [FIRST[:-1], SECOND[:-1]])

    def test_defers_even_valid_json_until_writer_appends_newline(self):
        self.source.write_bytes(FIRST + SECOND[:-1])
        with self.assertLogs(ingestion.LOGGER, level="WARNING"):
            status, counts, _ = self.run_cli(kafka=FakeKafka())
        self.assertEqual((status, counts["sent"], counts["deferred"]), (0, 1, 1))
        self.assertEqual(self.checkpoint_offset(), len(FIRST))
        with self.source.open("ab") as source:
            source.write(b"\n")
        kafka = FakeKafka()
        self.assertEqual(self.run_cli(kafka=kafka)[0], 0)
        self.assertEqual(kafka.attempts, [("posts.raw", None, SECOND[:-1])])

    def test_rejects_truncation_and_same_inode_prefix_changes(self):
        self.source.write_bytes(FIRST)
        self.assertEqual(self.run_cli(kafka=FakeKafka())[0], 0)
        for content, diagnostic in [(THIRD, "truncated"), (FIRST.replace(b"fb:1", b"fb:2"), "prefix changed")]:
            with self.subTest(diagnostic=diagnostic):
                self.source.write_bytes(content)
                with self.assertLogs(cli.LOGGER, level="ERROR") as logs:
                    status, _, connections = self.run_cli()
                self.assertIn(diagnostic, logs.output[0])
                self.assertEqual((status, connections), (1, 0))
                self.assertEqual(self.checkpoint_offset(), len(FIRST))

    def test_rejects_a_recreated_file_until_explicit_replay(self):
        self.source.write_bytes(FIRST)
        self.assertEqual(self.run_cli(kafka=FakeKafka())[0], 0)
        replacement = self.source.with_suffix(".replacement")
        replacement.write_bytes(SECOND)
        os.replace(replacement, self.source)
        with self.assertLogs(cli.LOGGER, level="ERROR") as logs:
            self.assertEqual(self.run_cli()[0], 1)
        self.assertIn("input was replaced", logs.output[0])
        self.assertEqual(self.run_cli("--replay", kafka=FakeKafka())[0], 0)
        self.assertEqual(self.checkpoint_offset(), len(SECOND))

    def test_rejects_a_second_publisher_for_same_input(self):
        self.source.write_bytes(FIRST)
        with self.checkpoint.with_suffix(".json.lock").open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertLogs(cli.LOGGER, level="ERROR") as logs:
                self.assertEqual(self.run_cli()[0], 1)
        self.assertIn("another Producer", logs.output[0])


@unittest.skipUnless(os.environ.get("SE363_KAFKA_INTEGRATION") == "1", "requires the local posts.raw topic")
class KafkaIntegrationTests(unittest.TestCase):
    def test_publish_consume_and_resume(self):
        from kafka import KafkaConsumer, TopicPartition

        source = Path(self.enterContext(tempfile.TemporaryDirectory())) / "posts.jsonl"
        bootstrap = os.environ.get("KAFKA_BOOTSTRAP_SERVERS") or "localhost:9092"
        command = [sys.executable, "-B", "-m", "producer", "--input", str(source), "--bootstrap-servers", bootstrap]
        consumer = KafkaConsumer(
            bootstrap_servers=bootstrap,
            bootstrap_timeout_ms=5_000,
            enable_auto_commit=False,
            allow_auto_create_topics=False,
        )
        self.addCleanup(consumer.close)
        partition = TopicPartition("posts.raw", 0)
        self.assertEqual(consumer.partitions_for_topic(partition.topic), {0})
        consumer.assign([partition])
        start = consumer.end_offsets([partition], timeout_ms=10_000)[partition]

        source.write_bytes(FIRST + SECOND)
        first_run = subprocess.run(command, capture_output=True, text=True, timeout=30)
        self.assertEqual(first_run.returncode, 0, first_run.stderr)
        self.assertIn("sent=2 ", first_run.stdout)
        resumed = subprocess.run(command, capture_output=True, text=True, timeout=30)
        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        self.assertIn("sent=0 ", resumed.stdout)
        self.assertEqual(consumer.end_offsets([partition], timeout_ms=10_000)[partition], start + 2)

        with source.open("ab") as output:
            output.write(THIRD)
        appended = subprocess.run(command, capture_output=True, text=True, timeout=30)
        self.assertEqual(appended.returncode, 0, appended.stderr)
        self.assertIn("sent=1 ", appended.stdout)
        self.assertEqual(consumer.end_offsets([partition], timeout_ms=10_000)[partition], start + 3)

        consumer.seek(partition, start)
        received = []
        while len(received) < 3:
            batch = consumer.poll(timeout_ms=10_000, max_records=3 - len(received))
            self.assertIn(partition, batch, "consumer did not receive the newly published records")
            received.extend(batch[partition])
        self.assertEqual([record.key for record in received], [b"fb:1", None, b"fb:3"])
        self.assertEqual([record.value for record in received], [FIRST[:-1], SECOND[:-1], THIRD[:-1]])
        self.assertEqual([json.loads(record.value) for record in received],
                         [json.loads(line) for line in source.read_bytes().splitlines()])


if __name__ == "__main__":
    unittest.main()
