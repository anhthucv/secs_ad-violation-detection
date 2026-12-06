import json
import logging
import os
import stat
import uuid
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal

from adapter.post_event import to_post_event

from . import checkpoint


LOGGER = logging.getLogger(__name__)


class IngestionError(Exception):
    pass


@dataclass
class Counts:
    read: int = 0
    valid: int = 0
    sent: int = 0
    failed: int = 0
    skipped: int = 0
    deferred: int = 0


def invalid_constant(value):
    raise ValueError(f"{value} is not a JSON constant")


def parse_record(payload, *, parse_int=Decimal):
    record = json.loads(payload.decode("utf-8"), parse_int=parse_int, parse_constant=invalid_constant)
    if not isinstance(record, dict):
        raise ValueError("expected a JSON object")
    return record


def message_key(record):
    post_id = record.get("post_id")
    if isinstance(post_id, str) and post_id.strip():
        try:
            return post_id.encode("utf-8")
        except UnicodeEncodeError:
            # A JSON escape can encode an unpaired surrogate, which cannot be a UTF-8 key.
            pass
    return None


def create_client(bootstrap_servers):
    try:
        from kafka import KafkaProducer
    except ImportError as exc:
        raise IngestionError("install the Kafka client from producer/requirements.txt") from exc

    return KafkaProducer(
        bootstrap_servers=bootstrap_servers,
        enable_idempotence=True,
        acks="all",
        bootstrap_timeout_ms=5_000,
        max_block_ms=5_000,
        request_timeout_ms=5_000,
        delivery_timeout_ms=10_000,
        allow_auto_create_topics=False,
    )


def ingest(
    input_path,
    topic,
    bootstrap_servers,
    *,
    dry_run,
    replay,
    counts,
    adapt=False,
    replay_run_id=None,
    media_uri_prefix=None,
):
    path = input_path.resolve(strict=True)
    if not stat.S_ISREG(path.stat().st_mode):
        raise IngestionError("input must be a regular JSONL file")
    state_path = checkpoint.checkpoint_for(path)
    destination = [bootstrap_servers, topic]
    client = None
    run_id = replay_run_id or f"run-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"

    with ExitStack() as resources:
        if not dry_run:
            resources.enter_context(checkpoint.lock_checkpoint(state_path, path))
        source = resources.enter_context(path.open("rb"))
        file_stat = os.fstat(source.fileno())
        identity = [file_stat.st_dev, file_stat.st_ino]
        snapshot_size = file_stat.st_size
        offset, digest = checkpoint.restore_progress(
            source, state_path, identity, destination, snapshot_size, resume=not dry_run and not replay,
        )
        checkpoint.check_input(path, identity, snapshot_size)
        LOGGER.info("Input %s, reading bytes %d to %d", path, offset, snapshot_size)

        while offset < snapshot_size:
            start = offset
            raw = source.readline(snapshot_size - start)
            checkpoint.check_input(path, identity, snapshot_size)
            if not raw.endswith(b"\n"):
                counts.deferred += 1
                LOGGER.warning("Byte %d: deferring record without a terminating newline", start)
                break

            counts.read += 1
            offset += len(raw)
            digest.update(raw)
            payload = raw.removesuffix(b"\n").removesuffix(b"\r")
            try:
                record = parse_record(payload, parse_int=None if adapt else Decimal)
                if adapt:
                    event = to_post_event(
                        record,
                        event_id=str(uuid.uuid4()),
                        replay_run_id=run_id,
                        ingested_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                        media_uri_prefix=media_uri_prefix,
                    )
                    payload = json.dumps(event, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            except (ValueError, RecursionError) as exc:
                counts.skipped += 1
                LOGGER.warning("Byte %d: skipped invalid record: %s", start, exc)
                continue

            counts.valid += 1
            if dry_run:
                continue
            try:
                if client is None:
                    client = create_client(bootstrap_servers)
                    resources.callback(client.close, timeout=0)
                client.send(topic, value=payload, key=message_key(record)).get(timeout=12)
            except Exception as exc:
                counts.failed += 1
                raise IngestionError(
                    f"byte {start}: Kafka delivery failed for {topic} at {bootstrap_servers}: {exc}"
                ) from exc

            counts.sent += 1
            try:
                checkpoint.check_input(path, identity, snapshot_size)
                checkpoint.save_checkpoint(state_path, identity, destination, offset, digest)
            except (OSError, checkpoint.CheckpointError) as exc:
                raise IngestionError(f"Kafka acknowledged byte {start}, but checkpoint update failed: {exc}") from exc
