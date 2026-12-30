"""Send Spark candidates through Stage 3 and `/predict`, then store one Prediction Event per post in the backend."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import signal
import sys
import time
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from http.client import HTTPException
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from jsonschema import Draft7Validator, FormatChecker  # noqa: E402

from ai.bridge import spark_output  # noqa: E402
from ai.stage3 import run_stage3  # noqa: E402
from ai.stage6.guardrail import build_prediction_event_v010  # noqa: E402
from crawler.crawl_posts import guess_category  # noqa: E402
from eval.schema import LABELS_6  # noqa: E402

DEFAULT_RUN_LABEL = "v1"
MAX_ID_LENGTH = 128  # backend V1__init_hitl_schema.sql; the JSON Schema has no limit
SCHEMA_PATH = REPO_ROOT / "contracts/prediction-event.schema.json"
DICTIONARY_PATH = REPO_ROOT / "streaming/dictionaries/dictionary-v1.json"
# Stage 3 says `asr_text`; the contract only knows `transcript_text`.
CLAIM_SOURCES = {"post_text": "post_text", "ocr_text": "ocr_text", "asr_text": "transcript_text"}


class StageError(Exception):
    """One post failed. `kind` is safe to log: it never quotes the post."""

    def __init__(self, stage: str, kind: str) -> None:
        super().__init__(f"{stage}: {kind}")
        self.stage, self.kind = stage, kind


class TooManyFailures(Exception):
    """Several posts in a row failed, so a service is probably down."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def make_event_id(replay_run_id: str, post_id: str, run_label: str) -> str:
    """Same label gives the same ID, so the backend keeps one copy. A new label stores a new result."""
    key = json.dumps([replay_run_id, post_id, run_label], ensure_ascii=False)
    return f"pred-{hashlib.sha256(key.encode('utf-8')).hexdigest()}"


def load_validator() -> Draft7Validator:
    checker = FormatChecker()
    if "date-time" not in checker.checkers:
        raise RuntimeError("rfc3339-validator is required to check processed_at")
    return Draft7Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8")), format_checker=checker)


def with_retry(call: Callable[[], Any], *, retries: int, delay: float) -> Any:
    """Retry lost connections, timeouts, HTTP 429 and 5xx, doubling the wait. Other errors fail at once."""
    for attempt in range(retries + 1):
        try:
            return call()
        except HTTPError as exc:
            exc.close()
            if attempt == retries or (exc.code != 429 and exc.code < 500):
                raise
        except (OSError, HTTPException):  # URLError, ConnectionError, TimeoutError, cut responses
            if attempt == retries:
                raise
        time.sleep(delay * 2**attempt)


def post_json(url: str, payload: dict[str, Any], *, stage: str, timeout: float, retries: int, delay: float) -> tuple[int, Any]:
    request = Request(url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                      headers={"Content-Type": "application/json"}, method="POST")

    def send() -> tuple[int, bytes]:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310
            return response.status, response.read()

    try:
        status, body = with_retry(send, retries=retries, delay=delay)
        return status, json.loads(body)
    except HTTPError as exc:
        raise StageError(stage, f"HTTP {exc.code}") from None
    except URLError as exc:
        raise StageError(stage, f"unreachable ({type(exc.reason).__name__})") from None
    except (OSError, HTTPException) as exc:
        raise StageError(stage, f"unreachable ({type(exc).__name__})") from None
    except ValueError:
        raise StageError(stage, "response is not JSON") from None


class State:
    """Files of one run label: finished posts, errors and the trace log. Nothing here quotes a post except `stage3/`."""

    def __init__(self, work_dir: Path, run_label: str) -> None:
        self.root = work_dir / run_label
        self.stage3 = self.root / "stage3"
        self.stage3.mkdir(parents=True, exist_ok=True)
        os.chmod(self.root, 0o700)
        self.progress_path = self.root / "progress.jsonl"
        self.errors_path = self.root / "errors.jsonl"
        self.trace_path = self.root / "trace.jsonl"

    @contextmanager
    def lock(self) -> Iterator[None]:
        with (self.root / "bridge.lock").open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError(f"another bridge is already using {self.root}") from None
            yield

    def check_backend(self, backend_url: str) -> None:
        """Progress says what one backend has, so it cannot be reused for another."""
        path = self.root / "config.json"
        if not path.exists():
            path.write_text(json.dumps({"backend_url": backend_url}) + "\n", encoding="utf-8")
        elif json.loads(path.read_text(encoding="utf-8")) != {"backend_url": backend_url}:
            raise ValueError(f"{self.root} was used with another --backend-url; choose another --work-dir or --run-label")

    def load(self) -> tuple[dict[str, str], set[str]]:
        """Return `{post_id: source_event_id}` of finished posts and the finished Parquet files."""
        for path in (self.progress_path, self.errors_path, self.trace_path):  # drop a last line cut by a crash
            data = path.read_bytes() if path.exists() else b""
            tail = data.rsplit(b"\n", 1)[-1]
            if tail:
                with path.open("r+b") as handle:
                    handle.truncate(len(data) - len(tail))
        posts: dict[str, str] = {}
        files: set[str] = set()
        if self.progress_path.exists():
            for line in self.progress_path.read_bytes().split(b"\n")[:-1]:
                record = json.loads(line)
                if "file" in record:
                    files.add(record["file"])
                else:
                    posts[record["post_id"]] = record["source_event_id"]
        return posts, files

    def append(self, path: Path, record: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())


class Bridge:
    def __init__(self, *, location: str, work_dir: Path, predict_url: str, backend_url: str,
                 run_label: str = DEFAULT_RUN_LABEL, retries: int = 3, retry_delay: float = 2.0,
                 max_consecutive_errors: int = 5, predict_timeout: float = 120.0, backend_timeout: float = 30.0,
                 stage3_options: dict[str, Any] | None = None) -> None:
        self.filesystem, self.input_root = spark_output.open_output(location)
        self.predict_url, self.backend_url = predict_url, backend_url.rstrip("/")
        self.run_label = run_label
        self.retries, self.retry_delay = retries, retry_delay
        self.max_consecutive_errors = max_consecutive_errors
        self.predict_timeout, self.backend_timeout = predict_timeout, backend_timeout
        self.stage3_options = dict(stage3_options or {})
        if not os.environ.get("STAGE3_DICTIONARY_PATH"):
            self.stage3_options.setdefault("dictionary_path", str(DICTIONARY_PATH))
        self.validator = load_validator()
        self.state = State(work_dir, run_label)
        self.done: dict[str, str] = {}
        self.done_files: set[str] = set()
        self.seen: set[str] = set()  # post IDs met in this process, failed ones included
        self.reviewed: set[str] = set()
        self.streak = 0
        self.counts: Counter[str] = Counter()

    # --- records -------------------------------------------------------------------------------------------

    def trace(self, row: dict[str, Any], stage: str, status: str, **extra: Any) -> None:
        record = {"at": _now(), "post_id": row.get("post_id"), "stage": stage, "status": status,
                  "source_event_id": row.get("source_event_id"), "event_id": row.get("event_id"), **extra}
        self.state.append(self.state.trace_path, record)
        print(json.dumps(record, ensure_ascii=False), flush=True)

    def finish(self, row: dict[str, Any], status: str) -> None:
        self.state.append(self.state.progress_path, {
            "post_id": row["post_id"], "source_event_id": row["source_event_id"], "event_id": row["event_id"],
            "status": status, "at": _now(),
        })
        self.done[row["post_id"]] = row["source_event_id"]
        self.counts[status] += 1

    def fail(self, row: dict[str, Any], error: StageError) -> None:
        """Log one failed post. It is not in `progress.jsonl`, so the next start runs it again."""
        self.counts["failed"] += 1
        self.state.append(self.state.errors_path, {
            "post_id": row["post_id"], "event_id": row["event_id"], "stage": error.stage,
            "error_type": error.kind, "failed_at": _now(),
        })
        self.trace(row, error.stage, "error", error_type=error.kind)

    # --- stages --------------------------------------------------------------------------------------------

    def _rows(self, name: str) -> list[dict[str, Any]]:
        """Read one Parquet file and keep the posts that still have to run, each `post_id` once per run label."""
        todo = []
        events = with_retry(lambda: list(spark_output.read_candidates(self.filesystem, self.input_root, name)),
                            retries=self.retries, delay=self.retry_delay)
        for event in events:
            row = {"post_id": event.get("post_id"), "replay_run_id": event.get("replay_run_id"),
                   "source_event_id": event.get("event_id"), "platform": event.get("platform"),
                   "post_text": event.get("post_text"), "media_items": event.get("media_items") or []}
            row["event_id"] = make_event_id(str(row["replay_run_id"]), str(row["post_id"]), self.run_label)
            ids = (row["post_id"], row["replay_run_id"], row["source_event_id"])
            if any(not isinstance(value, str) or not value.strip() or len(value) > MAX_ID_LENGTH for value in ids):
                self.fail(row, StageError("spark", f"an ID is empty or longer than {MAX_ID_LENGTH} characters"))
                continue
            post_id = row["post_id"]
            if post_id not in self.seen and self.done.get(post_id) == row["source_event_id"]:
                self.counts["already_handled"] += 1  # finished before a restart
                continue
            if post_id in self.seen or post_id in self.done:
                self.counts["duplicate"] += 1
                self.trace(row, "spark", "duplicate", file=name)
                continue
            self.seen.add(post_id)
            self.counts["read"] += 1
            self.trace(row, "spark", "read", file=name)
            row["product_category"] = guess_category(row["post_text"] or "")
            todo.append(row)
        return todo

    def _stage3(self, name: str, rows: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, str], bool]:
        """Run the existing Stage 3 batch for one Parquet file. Its output file is what lets a restart skip vLLM."""
        base = Path(name).name.split(".", 1)[0]
        source, output = self.state.stage3 / f"{base}.input.jsonl", self.state.stage3 / f"{base}.jsonl"
        fields = ("post_id", "post_text", "platform", "product_category", "media_items")
        source.write_text("".join(json.dumps({k: row[k] for k in fields}, ensure_ascii=False) + "\n" for row in rows),
                          encoding="utf-8")
        errors_path = run_stage3.errors_path(output)
        old_errors = errors_path.stat().st_size if errors_path.exists() else 0
        try:
            summary = run_stage3.run_pipeline(
                input_jsonl=source, out_jsonl=output, options=self.stage3_options, resume=True,
                max_consecutive_errors=self.max_consecutive_errors,
            )
        finally:
            source.unlink()
        self.counts["media_errors"] += summary["ocr_errors"] + summary["asr_errors"]

        def read(path: Path, start: int = 0) -> list[dict[str, Any]]:
            # Bytes, not splitlines(): post text may contain U+2028.
            return [json.loads(line) for line in path.read_bytes()[start:].split(b"\n") if line.strip()]

        errors = {e["post_id"]: e["error_type"] for e in read(errors_path, old_errors) if e["stage"] == "claims"}
        return {r["post_id"]: r for r in read(output)}, errors, summary["stopped_early"]

    def _predict(self, row: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        """Ask `/predict` about every claim and merge the answers into one event for the post."""
        started = time.perf_counter()
        guarded, versions = [], set()
        for claim in result["claims"]:
            request = {
                "post_id": row["post_id"], "claim_id": claim["claim_id"], "claim_text": claim["claim_text"],
                "claim_source": CLAIM_SOURCES[claim["claim_source"]], "platform": row["platform"],
                "product_category": row["product_category"], "domain": None,
                "source_event_id": row["source_event_id"], "replay_run_id": row["replay_run_id"],
            }
            _, answer = post_json(self.predict_url, request, stage="predict", timeout=self.predict_timeout,
                                  retries=self.retries, delay=self.retry_delay)
            if not isinstance(answer, dict) or answer.get("pred_label") not in LABELS_6:
                raise StageError("predict", "response has no known pred_label")
            event = answer.get("prediction_event")
            versions.add(str(event.get("model_version") or "") if isinstance(event, dict) else "")
            guarded.append({**answer, "claim_id": request["claim_id"], "claim_text": request["claim_text"], "claim_source": request["claim_source"]})
        if len(versions) != 1:
            raise StageError("predict", "model_version changed between claims")
        version = versions.pop()
        try:
            event = build_prediction_event_v010(
                post_id=row["post_id"], source_event_id=row["source_event_id"], replay_run_id=row["replay_run_id"],
                guarded_results=guarded, processing_time_ms=(time.perf_counter() - started) * 1000.0,
                event_id=row["event_id"], **({"model_version": version} if version else {}),
            )
        except (AttributeError, KeyError, TypeError, ValueError):
            raise StageError("predict", "response has an unexpected shape") from None
        error = next(self.validator.iter_errors(event), None)
        if error is not None:
            where = "/".join(map(str, error.absolute_path)) or "event"
            raise StageError("schema", f"{where} breaks rule {error.validator}")
        return event

    def _send(self, row: dict[str, Any], event: dict[str, Any]) -> bool:
        status, stored = post_json(f"{self.backend_url}/api/v1/predictions", event, stage="backend",
                                   timeout=self.backend_timeout, retries=self.retries, delay=self.retry_delay)
        if status not in (200, 201) or not isinstance(stored, dict) or stored.get("event_id") != row["event_id"]:
            raise StageError("backend", "response does not confirm the event")
        return status == 201

    def _finish_post(self, row: dict[str, Any], result: dict[str, Any]) -> None:
        self.trace(row, "stage3", "ok", claims=len(result["claims"]), ocr_status=result.get("ocr_status"),
                   asr_status=result.get("asr_status"))
        if not result["claims"]:
            self.trace(row, "stage3", "no_claims")
            self.finish(row, "no_claims")
            return
        event = self._predict(row, result)
        self.trace(row, "predict", "ok", checks={c["type"]: c["status"] for c in event["checks"]})
        created = self._send(row, event)
        self.trace(row, "backend", "created" if created else "already_stored")
        self.counts["already_in_backend"] += not created
        self.finish(row, "sent")

    # --- runs ----------------------------------------------------------------------------------------------

    def run_once(self) -> None:
        """Handle every committed Parquet file that is not finished yet."""
        files = with_retry(lambda: spark_output.committed_files(self.filesystem, self.input_root),
                           retries=self.retries, delay=self.retry_delay)
        candidates, review = spark_output.split_routes(files)
        fresh = [name for name in review if name not in self.reviewed]
        self.counts["review_not_sent"] += with_retry(
            lambda: spark_output.count_rows(self.filesystem, self.input_root, fresh),
            retries=self.retries, delay=self.retry_delay)
        self.reviewed.update(fresh)

        for name in candidates:
            if name in self.done_files:
                continue
            failed_before = self.counts["failed"]
            self._handle_file(name)
            self.done_files.add(name)
            if self.counts["failed"] == failed_before:  # otherwise the next start reads it again
                self.state.append(self.state.progress_path, {"file": name, "at": _now()})

    def _handle_file(self, name: str) -> None:
        rows = self._rows(name)
        if not rows:
            return
        results, errors, stopped = self._stage3(name, rows)
        for row in rows:
            post_id = row["post_id"]
            if post_id not in results and post_id not in errors:
                continue  # Stage 3 stopped before this post
            try:
                if post_id not in results:
                    raise StageError("stage3", errors[post_id])
                self._finish_post(row, results[post_id])
                self.streak = 0
                continue
            except StageError as exc:
                error = exc
            except Exception as exc:  # one bad post must not stop the others
                error = StageError("bridge", type(exc).__name__)
            self.fail(row, error)
            self.streak += 1
            if self.streak >= self.max_consecutive_errors:
                raise TooManyFailures(f"{self.streak} posts in a row failed, the last at {error.stage}: {error.kind}")
        if stopped:
            raise TooManyFailures("Stage 3 stopped after several failed posts in a row; vLLM may be down")

    def summary(self) -> dict[str, int]:
        names = ("read", "sent", "already_in_backend", "no_claims", "duplicate", "failed", "already_handled",
                 "review_not_sent", "media_errors")
        return {"run_label": self.run_label, **{name: self.counts[name] for name in names}}

    def run(self, *, watch: bool = False, poll_seconds: float = 10.0) -> int:
        with self.state.lock():
            self.state.check_backend(self.backend_url)
            self.done, self.done_files = self.state.load()
            code, waiting, last = 0, False, None
            try:
                while True:
                    try:
                        self.run_once()
                    except spark_output.NotStartedError as exc:
                        if not watch:
                            raise
                        if not waiting:
                            print(f"waiting for Spark: {exc}", file=sys.stderr, flush=True)
                            waiting = True
                    if not watch:
                        break
                    if self.summary() != last:
                        last = self.summary()
                        print(json.dumps({"summary": last}), flush=True)
                    time.sleep(poll_seconds)
            except TooManyFailures as exc:
                print(f"Stopped: {exc}. Fix the service, then run the same command again.", file=sys.stderr, flush=True)
                code = 1
            except KeyboardInterrupt:
                print("Stopped by the user. Run the same command to continue.", file=sys.stderr, flush=True)
                code = 0 if watch else 130
            finally:
                print(json.dumps({"summary": self.summary()}, indent=2), flush=True)
            return code or int(self.counts["failed"] > 0)


def _http_url(value: str) -> str:
    url = urlsplit(value)
    if url.scheme not in ("http", "https") or not url.hostname or url.username is not None:
        raise argparse.ArgumentTypeError("must be an http(s) URL without credentials")
    return value


def _run_label(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", value):
        raise argparse.ArgumentTypeError("use 1-64 letters, digits, dots, dashes or underscores")
    return value


def main(argv: list[str] | None = None) -> int:
    env = os.environ.get
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=env("BRIDGE_INPUT"), help="--output of streaming.pipeline: folder or s3a://bucket/prefix")
    parser.add_argument("--work-dir", type=Path, default=env("BRIDGE_WORK_DIR"), help="state folder outside the repo; holds post text")
    parser.add_argument("--predict-url", type=_http_url, default=env("BRIDGE_PREDICT_URL"), help="e.g. http://127.0.0.1:8020/predict")
    parser.add_argument("--backend-url", type=_http_url, default=env("BRIDGE_BACKEND_URL"), help="e.g. http://127.0.0.1:8085")
    parser.add_argument("--run-label", type=_run_label, default=DEFAULT_RUN_LABEL,
                        help="change it to store new results, for example after changing the model (default: %(default)s)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--once", action="store_true", help="handle what Spark has committed, then exit")
    mode.add_argument("--watch", action="store_true", help="keep waiting for new Parquet files")
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    parser.add_argument("--retries", type=int, default=3, help="extra attempts after a temporary error")
    parser.add_argument("--retry-delay", type=float, default=2.0, help="first wait in seconds; doubles each time")
    parser.add_argument("--max-consecutive-errors", type=int, default=5)
    parser.add_argument("--predict-timeout", type=float, default=120.0)
    parser.add_argument("--backend-timeout", type=float, default=30.0)
    # Other Stage 3 settings come from the variables that ai/stage3/tasks.py already reads.
    parser.add_argument("--claim-backend", choices=["vllm", "rule"], default=None, help="default: STAGE3_CLAIM_BACKEND or vllm")
    parser.add_argument("--media-base-dir", default=None)
    parser.add_argument("--enable-live-ocr", action="store_true")
    parser.add_argument("--ocr-gpu", action="store_true")
    args = parser.parse_args(argv)

    for name in ("input", "work_dir", "predict_url", "backend_url"):
        if not getattr(args, name):
            parser.error(f"--{name.replace('_', '-')} or BRIDGE_{name.upper()} is required")
    if args.retries < 0 or args.retry_delay < 0 or args.poll_seconds <= 0 or args.max_consecutive_errors < 1:
        parser.error("retries and delays cannot be negative; --poll-seconds and --max-consecutive-errors must be positive")
    work_dir = args.work_dir.resolve()
    if work_dir.is_relative_to(REPO_ROOT):
        parser.error("--work-dir must be outside the repository: it holds post text")

    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        bridge = Bridge(
            location=args.input, work_dir=work_dir, predict_url=args.predict_url, backend_url=args.backend_url,
            run_label=args.run_label, retries=args.retries, retry_delay=args.retry_delay,
            max_consecutive_errors=args.max_consecutive_errors, predict_timeout=args.predict_timeout,
            backend_timeout=args.backend_timeout,
            stage3_options={"backend": args.claim_backend, "media_base_dir": args.media_base_dir,
                            "enable_live_ocr": args.enable_live_ocr, "ocr_gpu": args.ocr_gpu},
        )
        return bridge.run(watch=args.watch, poll_seconds=args.poll_seconds)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
