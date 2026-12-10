"""Storage sinks for resumable JSONL output, artifacts, and pipeline streaming."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Protocol, TextIO

from .schema import CrawlRecord

LOG = logging.getLogger(__name__)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    payload = json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8", "replace")
    temporary.write_bytes(payload)
    temporary.replace(path)


class PostStore:
    """Append-only JSONL store with crash-safe resume and `post_id` deduplication."""

    def __init__(self, output: Path, *, nested_post_key: str | None = None) -> None:
        self.output = output
        self.nested_post_key = nested_post_key
        self.seen: set[str] = set()
        if output.exists():
            for number, line in enumerate(output.read_text(encoding="utf-8-sig").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    post_id = row[nested_post_key]["post_id"] if nested_post_key else row["post_id"]
                    self.seen.add(post_id)
                except (ValueError, KeyError, TypeError) as exc:
                    LOG.warning("Skipping corrupt JSONL record at %s:%d: %s", output, number, exc)

    def ensure_file(self) -> None:
        self.output.parent.mkdir(parents=True, exist_ok=True)
        if not self.output.exists():
            self.output.touch()

    def append(self, row: dict[str, Any]) -> bool:
        post_id = row[self.nested_post_key]["post_id"] if self.nested_post_key else row["post_id"]
        if post_id in self.seen:
            return False
        self.output.parent.mkdir(parents=True, exist_ok=True)
        with self.output.open("a", encoding="utf-8", newline="\n") as stream:
            if self.output.stat().st_size:
                with self.output.open("rb") as existing:
                    existing.seek(-1, 2)
                    if existing.read(1) != b"\n":
                        stream.write("\n")
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
        self.seen.add(post_id)
        return True


class PipelineSink(Protocol):
    """Protocol implemented by downstream storage or streaming sinks."""

    def seen_ids(self) -> set[str]: ...

    def write(self, record: CrawlRecord) -> bool: ...


class JsonlSink:
    """Persist flat posts JSONL plus optional artifact metadata and pipeline events."""

    def __init__(
        self,
        output: Path,
        *,
        artifact_root: Path | None = None,
        pipeline_output: Path | None = None,
        write_artifacts: bool = True,
        save_raw_payload: bool = True,
    ) -> None:
        self.store = PostStore(output)
        self.output = output
        self.artifact_root = artifact_root if artifact_root is not None else (output.parent / f"{output.stem}_artifacts")
        self.pipeline_store = PostStore(pipeline_output, nested_post_key="post") if pipeline_output else None
        self.write_artifacts = write_artifacts
        self.save_raw_payload = save_raw_payload

    def ensure_file(self) -> None:
        self.store.ensure_file()

    def seen_ids(self) -> set[str]:
        return set(self.store.seen)

    def write(self, record: CrawlRecord) -> bool:
        post = record.to_post()
        if not self.store.append(post):
            return False
        if self.write_artifacts:
            folder = self.artifact_root / "tiki" / record.product.stable_id
            folder.mkdir(parents=True, exist_ok=True)
            write_json(folder / "metadata.json", record.to_metadata())
            if self.save_raw_payload and record.raw_payload is not None:
                write_json(folder / "raw_payload.json", record.raw_payload)
        if self.pipeline_store is not None:
            self.pipeline_store.append(record.to_pipeline_event(include_raw=False))
        return True


class StdoutSink:
    """Emit newline-delimited JSON records to a stream for Unix/Kafka pipe stages."""

    def __init__(
        self,
        stream: TextIO | None = None,
        *,
        event_mode: bool = False,
        include_raw: bool = False,
    ) -> None:
        self.stream = stream or sys.stdout
        self.event_mode = event_mode
        self.include_raw = include_raw
        self._seen: set[str] = set()

    def seen_ids(self) -> set[str]:
        return set(self._seen)

    def write(self, record: CrawlRecord) -> bool:
        post_id = record.product.post_id
        if post_id in self._seen:
            return False
        payload = (
            record.to_pipeline_event(include_raw=self.include_raw)
            if self.event_mode
            else record.to_post()
        )
        self.stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.stream.flush()
        self._seen.add(post_id)
        return True
