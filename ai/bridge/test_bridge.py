"""Bridge tests with invented posts, hand-written Parquet and fake Stage 3, `/predict` and backend services."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.parse import quote

import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.bridge import run_bridge, spark_output  # noqa: E402
from ai.stage6.guardrail import build_prediction_event_v010, verify_and_guardrail  # noqa: E402

SECRET = "Nguyễn Văn Bịa 0912 345 678"
MEDIA = pa.list_(pa.struct([("type", pa.string()), ("path", pa.string())]))
EVENT = pa.struct([("schema_version", pa.string()), ("event_id", pa.string()), ("replay_run_id", pa.string()),
                   ("post_id", pa.string()), ("post_text", pa.string()), ("media_items", MEDIA),
                   ("platform", pa.string()), ("publisher_name", pa.string())])


def post(number, run="run-1", event=None, text=None):
    return {"schema_version": "0.2.0", "event_id": event or f"evt-{run}-{number}", "replay_run_id": run,
            "post_id": f"facebook:{number}", "post_text": text or f"Viên uống bịa số {number} chữa khỏi mất ngủ. {SECRET}",
            "media_items": [], "platform": "facebook", "publisher_name": SECRET}


class FakeSpark:
    """Writes files the way Spark's file sink does: data under `route=...`, one log per batch, `.compact` logs."""

    def __init__(self, root: Path):
        self.root, self.batch, self.entries = root, 0, []
        (root / "_spark_metadata").mkdir(parents=True)

    def data(self, posts, route="candidate"):
        folder = self.root / f"route={route}"
        folder.mkdir(exist_ok=True)
        path = folder / f"part-{len(list(self.root.rglob('*.parquet'))):05d}-abc.c000.snappy.parquet"
        table = pa.table({"status": pa.array(["valid"] * len(posts)), "event": pa.array(posts, EVENT),
                          "is_candidate": pa.array([route == "candidate"] * len(posts))})
        pq.write_table(table, path)
        return path

    def entry(self, path, action="add"):
        return json.dumps({"path": "file://" + quote(str(path)), "size": path.stat().st_size, "isDir": False,
                           "modificationTime": 1, "blockReplication": 1, "blockSize": 1, "action": action})

    def log(self, name, entries):
        (self.root / "_spark_metadata" / name).write_text("\n".join(["v1", *entries]), encoding="utf-8")

    def commit(self, *posts, route="candidate"):
        entry = self.entry(self.data(list(posts), route))
        self.entries.append(entry)
        self.log(str(self.batch), [entry])
        self.batch += 1


class Service:
    """HTTP server on a free port. `answer(body)` returns `(status, json)`."""

    def __init__(self, answer):
        self.requests, self.down = [], 0
        service = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                service.requests.append((self.path, body))
                if service.down:
                    service.down -= 1
                    status, reply = 503, {"message": f"down {SECRET}"}
                else:
                    status, reply = answer(body)
                data = json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def fake_stage3(row, **options):
    claims = [{"claim_id": f"C{i}", "claim_text": f"{row['post_id']} câu {i} {SECRET}", "claim_source": source}
              for i, source in enumerate(("post_text", "asr_text"), start=1)]
    return {"post_id": row["post_id"], "claims": claims, "claim_count": len(claims), "ocr_status": "skipped_no_image",
            "ocr_text": "", "asr_status": "skipped_no_video", "asr_text": ""}


class BridgeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.spark = FakeSpark(self.root / "spark out")
        self.work = self.root / "work"
        self.stored = {}
        self.bad_predict = {}
        self.predict = Service(self._predict)
        self.backend = Service(self._store)
        self.addCleanup(self.predict.close)
        self.addCleanup(self.backend.close)
        self.stage3 = patch("ai.stage3.run_stage3.process_post_sync", side_effect=fake_stage3).start()
        self.addCleanup(patch.stopall)

    def _predict(self, body):
        """Same steps and same answer shape as ai/stage6/service.py, with a fixed verdict instead of a model."""
        if body["post_id"] in self.bad_predict:
            return self.bad_predict[body["post_id"]]
        guarded = verify_and_guardrail({
            **body, "pred_label": "PROHIBITED_MEDICAL_CLAIM", "reason": "bịa",
            "citations": [{"doc_id": "luat-1", "quote": "cấm"}],
            "retrieved_contexts": [{"doc_id": "luat-1", "text": "điều cấm"}],
        })
        event = build_prediction_event_v010(post_id=body["post_id"], source_event_id=body["source_event_id"],
                                            replay_run_id=body["replay_run_id"], guarded_results=[guarded])
        return 200, {**guarded, "prediction_event": event}

    def _store(self, event):
        """Same rule as PredictionHitlService: the first event with an ID wins."""
        created = event["event_id"] not in self.stored
        self.stored.setdefault(event["event_id"], event)
        return (201 if created else 200), self.stored[event["event_id"]]

    def run_bridge(self, *extra, mode="--once"):
        out, err = io.StringIO(), io.StringIO()
        argv = ["--input", str(self.spark.root), "--work-dir", str(self.work), "--predict-url", f"{self.predict.url}/predict",
                "--backend-url", self.backend.url, "--retry-delay", "0", mode, *extra]
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = run_bridge.main(argv)
            except SystemExit as exc:
                code = exc.code
        self.output, self.err = out.getvalue(), err.getvalue()
        start = self.output.rfind('{\n  "summary"')
        self.summary = json.loads(self.output[start:])["summary"] if start >= 0 else None
        return code

    def records(self, name, label="v1"):
        path = self.work / label / name
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []

    def stored_posts(self):
        return sorted(event["post_id"] for event in self.stored.values())

    # --- normal flow ---

    def test_posts_go_from_parquet_to_backend(self):
        self.spark.commit(post(1), post(2))
        self.spark.commit(post(3))
        self.spark.commit(post(8), route="review")
        self.spark.commit(post(9), route="not_candidate")
        self.spark.data([post(7)])  # written by Spark but never committed
        self.assertEqual(self.run_bridge(), 0)
        self.assertEqual(self.stored_posts(), ["facebook:1", "facebook:2", "facebook:3"])
        self.assertEqual(len(self.backend.requests), 3)  # one event per post, not per claim
        self.assertEqual((self.summary["read"], self.summary["sent"], self.summary["review_not_sent"]), (3, 3, 1))

        event = next(e for e in self.stored.values() if e["post_id"] == "facebook:1")
        self.assertEqual((event["source_event_id"], event["replay_run_id"]), ("evt-run-1-1", "run-1"))
        check = next(c for c in event["checks"] if c["type"] == "prohibited_claim")
        self.assertEqual([e["source"] for e in check["evidence"]], ["post_text", "transcript_text"])
        self.assertEqual([e["claim_id"] for e in check["evidence"]], ["C1", "C2"])
        request = self.predict.requests[0][1]
        self.assertEqual(request["product_category"], run_bridge.guess_category(post(1)["post_text"]))
        self.assertNotEqual(request["product_category"], "khac")
        self.assertIsNone(request["domain"])
        trace = [(r["stage"], r["status"]) for r in self.records("trace.jsonl") if r["post_id"] == "facebook:1"]
        self.assertEqual(trace, [("spark", "read"), ("stage3", "ok"), ("predict", "ok"), ("backend", "created")])

    def test_real_stage3_rule_backend_fits(self):
        patch.stopall()
        self.spark.commit(post(1))
        self.assertEqual(self.run_bridge("--claim-backend", "rule"), 0)
        self.assertEqual(self.stored_posts(), ["facebook:1"])

    def test_no_claims_is_recorded_but_not_sent(self):
        self.stage3.side_effect = lambda row, **o: {**fake_stage3(row), "claims": [], "claim_count": 0}
        self.spark.commit(post(1))
        self.assertEqual(self.run_bridge(), 0)
        self.assertEqual((self.summary["no_claims"], self.backend.requests, self.predict.requests), (1, [], []))
        self.assertEqual(self.records("progress.jsonl")[0]["status"], "no_claims")

    def test_watch_picks_up_new_files(self):
        polls = []

        def sleep(seconds):
            if seconds != 3:
                return
            polls.append(len(self.stored))
            if len(polls) == 1:
                self.spark.commit(post(1))
            elif len(polls) == 2:
                self.spark.commit(post(2))
            elif len(polls) == 4:
                raise KeyboardInterrupt

        with patch("ai.bridge.run_bridge.time.sleep", side_effect=sleep):
            self.assertEqual(self.run_bridge("--poll-seconds", "3", mode="--watch"), 0)
        self.assertEqual(polls, [0, 1, 2, 2])
        self.assertIn("waiting for Spark", self.err)
        self.assertEqual(len(self.backend.requests), 2)

    # --- running again ---

    def test_second_run_sends_nothing(self):
        self.spark.commit(post(1), post(2))
        self.run_bridge()
        self.assertEqual(self.run_bridge(), 0)
        self.assertEqual((len(self.backend.requests), self.stage3.call_count, self.summary["sent"]), (2, 2, 0))

    def test_lost_state_does_not_store_twice(self):
        self.spark.commit(post(1))
        self.run_bridge()
        self.work.rename(self.root / "old")
        self.assertEqual(self.run_bridge(), 0)
        self.assertEqual((len(self.stored), self.summary["already_in_backend"]), (1, 1))

    def test_interrupted_run_continues(self):
        self.spark.commit(post(1), post(2), post(3))
        self.spark.commit(post(4))
        real_store = self.backend.requests
        original = run_bridge.Bridge._send

        def interrupt(bridge, row, event):
            if row["post_id"] == "facebook:2":
                raise KeyboardInterrupt
            return original(bridge, row, event)

        with patch.object(run_bridge.Bridge, "_send", interrupt):
            self.assertEqual(self.run_bridge(), 130)
        self.assertEqual(self.stored_posts(), ["facebook:1"])
        with (self.work / "v1/progress.jsonl").open("a") as handle:
            handle.write('{"post_id": "facebook:3", "sou')  # line cut by a crash
        self.assertEqual(self.run_bridge(), 0)
        self.assertEqual(self.stored_posts(), [f"facebook:{n}" for n in range(1, 5)])
        self.assertEqual(len(real_store), 4)
        self.assertEqual(self.stage3.call_count, 4)  # Stage 3 results from the first run are reused

    def test_run_label_decides_whether_results_are_new(self):
        self.spark.commit(post(1))
        self.run_bridge("--run-label", "model-a")
        self.run_bridge("--run-label", "model-a")
        self.assertEqual((len(self.stored), len(self.backend.requests)), (1, 1))
        self.assertEqual(self.run_bridge("--run-label", "model-b"), 0)
        self.assertEqual((len(self.stored), self.stored_posts()), (2, ["facebook:1", "facebook:1"]))
        self.assertEqual(self.stage3.call_count, 2)  # state is kept per label
        self.assertEqual(run_bridge.make_event_id("r", "p", "x"), run_bridge.make_event_id("r", "p", "x"))
        ids = {run_bridge.make_event_id(*key) for key in (("r", "p", "x"), ("r", "p", "y"), ("r2", "p", "x"), ("r", "p2", "x"))}
        self.assertEqual(len(ids), 4)
        self.assertLessEqual(max(map(len, ids)), run_bridge.MAX_ID_LENGTH)

    def test_repeated_post_id_runs_once(self):
        self.spark.commit(post(1), post(1, event="resent"))
        self.spark.commit(post(1, run="run-2"), post(2))
        self.assertEqual(self.run_bridge(), 0)
        self.assertEqual((self.stored_posts(), self.summary["duplicate"]), (["facebook:1", "facebook:2"], 2))
        self.spark.commit(post(1, run="run-3"))
        self.run_bridge()
        self.assertEqual((len(self.stored), self.summary["duplicate"]), (2, 1))
        self.assertEqual(sum(r["status"] == "duplicate" for r in self.records("trace.jsonl")), 3)

    # --- errors ---

    def test_one_bad_post_does_not_stop_the_others(self):
        def stage3(row, **options):
            if row["post_id"] == "facebook:2":
                raise ValueError(f"bad {SECRET}")
            return fake_stage3(row)

        self.stage3.side_effect = stage3
        self.bad_predict["facebook:3"] = (400, {"detail": SECRET})
        self.spark.commit(*(post(n) for n in range(1, 5)))
        self.assertEqual(self.run_bridge(), 1)
        self.assertEqual(self.stored_posts(), ["facebook:1", "facebook:4"])
        errors = [(e["post_id"], e["stage"], e["error_type"]) for e in self.records("errors.jsonl")]
        self.assertEqual(errors, [("facebook:2", "stage3", "ValueError"), ("facebook:3", "predict", "HTTP 400")])
        self.assertEqual(sum(b["post_id"] == "facebook:3" for _, b in self.predict.requests), 1)  # 4xx is not retried

        self.bad_predict.clear()
        self.stage3.side_effect = fake_stage3
        self.assertEqual(self.run_bridge(), 0)
        self.assertEqual(self.stored_posts(), [f"facebook:{n}" for n in range(1, 5)])

    def test_event_breaking_the_schema_is_not_sent(self):
        real = run_bridge.build_prediction_event_v010
        self.spark.commit(post(1), post(2), post(3))
        broken = {"facebook:1": {"processed_at": "2026-12-30 10:00"}, "facebook:2": {"note": SECRET}}

        def build(**kwargs):
            return {**real(**kwargs), **broken.get(kwargs["post_id"], {})}

        with patch("ai.bridge.run_bridge.build_prediction_event_v010", build):
            self.assertEqual(self.run_bridge(), 1)
        self.assertEqual([body["post_id"] for _, body in self.backend.requests], ["facebook:3"])
        self.assertEqual([(e["post_id"], e["stage"]) for e in self.records("errors.jsonl")],
                         [("facebook:1", "schema"), ("facebook:2", "schema")])

    def test_ids_too_long_for_the_backend_are_not_sent(self):
        self.spark.commit(post("9" * 130), post(1))
        self.assertEqual(self.run_bridge(), 1)
        self.assertEqual(self.stored_posts(), ["facebook:1"])

    def test_unknown_label_is_an_error(self):
        self.bad_predict["facebook:1"] = (200, {"pred_label": "???"})
        self.spark.commit(post(1))
        self.assertEqual((self.run_bridge(), self.backend.requests), (1, []))

    def test_temporary_errors_are_retried(self):
        self.predict.down = self.backend.down = 2
        self.spark.commit(post(1))
        self.assertEqual(self.run_bridge("--retries", "2"), 0)
        self.assertEqual((len(self.predict.requests), len(self.backend.requests)), (4, 3))

    def test_service_down_stops_after_limited_retries(self):
        for name in ("predict", "backend"):
            with self.subTest(name):
                self.setUp()
                getattr(self, name).down = 10**6
                self.spark.commit(*(post(n) for n in range(1, 7)))
                self.assertEqual(self.run_bridge("--retries", "1", "--max-consecutive-errors", "3"), 1)
                self.assertEqual(len(getattr(self, name).requests), 6)  # 3 posts, 2 attempts each
                self.assertIn(f"3 posts in a row failed, the last at {name}: HTTP 503", self.err)
                self.assertEqual(self.stored, {})
                getattr(self, name).down = 0
                self.assertEqual(self.run_bridge(), 0)
                self.assertEqual(len(self.stored), 6)

    def test_closed_port_is_reported(self):
        self.spark.commit(post(1))
        self.backend.close()
        self.assertEqual(self.run_bridge("--retries", "1"), 1)
        self.assertEqual(self.records("errors.jsonl")[0]["error_type"], "unreachable (ConnectionRefusedError)")

    def test_stage3_down_stops_the_run(self):
        self.stage3.side_effect = ConnectionRefusedError
        self.spark.commit(*(post(n) for n in range(1, 5)))
        self.assertEqual(self.run_bridge("--max-consecutive-errors", "2"), 1)
        self.assertEqual((self.stage3.call_count, self.summary["failed"]), (2, 2))
        self.assertIn("stage3", self.err)

    # --- privacy ---

    def test_logs_have_no_post_content(self):
        def stage3(row, **options):
            if row["post_id"] == "facebook:2":
                raise ValueError(SECRET)
            result = fake_stage3(row)
            if row["post_id"] == "facebook:4":
                result["claims"][0]["claim_source"] = SECRET  # unexpected value, raises KeyError(SECRET)
            return result

        self.stage3.side_effect = stage3
        self.bad_predict["facebook:3"] = (500, {"detail": SECRET})
        self.spark.commit(*(post(n) for n in range(1, 5)))
        self.run_bridge("--retries", "0")
        self.assertEqual([e["error_type"] for e in self.records("errors.jsonl")], ["ValueError", "HTTP 500", "KeyError"])
        state = self.work / "v1"
        logs = self.output + self.err + "".join(p.read_text(encoding="utf-8") for p in state.glob("*.json*"))
        for text in (SECRET, "Nguyễn", "0912", "mất ngủ", "câu 1"):
            self.assertNotIn(text, logs)
        self.assertEqual(list((state / "stage3").glob("*.input.jsonl")), [])

    def test_work_dir_must_be_outside_the_repo(self):
        self.work = REPO_ROOT / "ai/outputs/bridge"
        self.assertEqual(self.run_bridge(), 2)
        self.assertFalse(self.work.exists())


class SparkOutputTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.spark = FakeSpark(Path(folder.name).resolve() / "out")

    def files(self):
        return spark_output.committed_files(*spark_output.open_output(str(self.spark.root)))

    def numbers(self):
        return [int(Path(name).name[5:10]) for name in self.files()]

    def test_compact_and_plain_logs(self):
        for number in range(13):
            self.spark.commit(post(number))
        self.assertEqual(self.numbers(), list(range(13)))
        # Spark's 10th batch is a compact log; the logs it replaces are still on disk.
        self.spark.log("9.compact", self.spark.entries[:10])
        (self.spark.root / "_spark_metadata/9").unlink()
        (self.spark.root / "_spark_metadata/.12.crc").write_text("x")
        (self.spark.root / "_spark_metadata/.13.abc.tmp").write_text("half")
        self.assertEqual(self.numbers(), list(range(13)))
        for number in range(9):  # later Spark deletes them
            (self.spark.root / f"_spark_metadata/{number}").unlink()
        self.assertEqual(self.numbers(), list(range(13)))
        # A second compact log replaces the first one and everything before it.
        self.spark.log("19.compact", self.spark.entries)
        self.assertEqual(self.numbers(), list(range(13)))

    def test_deleted_files_and_missing_logs(self):
        for number in range(3):
            self.spark.commit(post(number))
        first = next(self.spark.root.rglob("part-00000*"))
        self.spark.log("3", [self.spark.entry(first, "delete")])
        self.assertEqual(self.numbers(), [1, 2])
        (self.spark.root / "_spark_metadata/1").unlink()
        with self.assertRaisesRegex(spark_output.SparkOutputError, "incomplete"):
            self.files()

    def test_output_that_cannot_be_used(self):
        with self.assertRaises(spark_output.NotStartedError):
            self.files()
        with self.assertRaisesRegex(spark_output.SparkOutputError, "candidate-rule"):
            spark_output.split_routes(["status=valid/part-0.parquet"])
        with patch.dict("os.environ", {}, clear=True), self.assertRaisesRegex(spark_output.SparkOutputError, "AWS_SECRET"):
            spark_output.open_output("s3a://bucket/prefix")

    def test_minio_settings(self):
        env = {"VIETREGGUARD_MINIO_ENDPOINT": "http://127.0.0.1:9000", "AWS_ACCESS_KEY_ID": "a", "AWS_SECRET_ACCESS_KEY": "b"}
        with patch.dict("os.environ", env), patch("ai.bridge.spark_output.pafs.S3FileSystem") as s3:
            _, root = spark_output.open_output("s3a://bucket/spark/out/")
        self.assertEqual(root, "bucket/spark/out")
        self.assertEqual((s3.call_args.kwargs["endpoint_override"], s3.call_args.kwargs["scheme"]), ("127.0.0.1:9000", "http"))


if __name__ == "__main__":
    unittest.main()
