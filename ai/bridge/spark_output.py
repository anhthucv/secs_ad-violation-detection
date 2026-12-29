"""Read the candidate posts that `streaming/pipeline.py` committed, from a local folder or MinIO."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import unquote, urlsplit

import pyarrow.fs as pafs
import pyarrow.parquet as pq

METADATA_DIR = "_spark_metadata"
COMPACT_SUFFIX = ".compact"
# Only what the later stages need: publisher names and links stay in the Parquet.
EVENT_FIELDS = ("event_id", "replay_run_id", "post_id", "post_text", "platform", "media_items")


class SparkOutputError(ValueError):
    """The folder is not a usable output of the Spark pipeline."""


class NotStartedError(SparkOutputError):
    """Spark has not committed anything yet."""


def open_output(location: str) -> tuple[pafs.FileSystem, str]:
    """Return the filesystem and root path for a local folder or an `s3a://bucket/prefix`."""
    url = urlsplit(location)
    if url.scheme not in ("s3", "s3a"):
        if "://" in location:
            raise SparkOutputError("input must be a local folder or s3a://bucket/prefix")
        return pafs.LocalFileSystem(), str(Path(location).resolve())
    if not url.netloc or not url.path.strip("/"):
        raise SparkOutputError("input must be s3a://bucket/non-empty-prefix")
    names = ("VIETREGGUARD_MINIO_ENDPOINT", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")
    missing = [name for name in names if not os.environ.get(name)]
    if missing:
        raise SparkOutputError(f"missing MinIO environment variables: {', '.join(missing)}")
    endpoint = urlsplit(os.environ["VIETREGGUARD_MINIO_ENDPOINT"])
    if endpoint.scheme not in ("http", "https") or not endpoint.hostname or endpoint.username is not None:
        raise SparkOutputError("VIETREGGUARD_MINIO_ENDPOINT must be an HTTP(S) endpoint without credentials")
    filesystem = pafs.S3FileSystem(
        access_key=os.environ["AWS_ACCESS_KEY_ID"], secret_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        endpoint_override=endpoint.netloc, scheme=endpoint.scheme, region=os.environ.get("AWS_REGION") or "us-east-1",
    )
    return filesystem, f"{url.netloc}/{url.path.strip('/')}"


def _log_entries(filesystem: pafs.FileSystem, path: str) -> list[dict[str, Any]]:
    with filesystem.open_input_stream(path) as stream:
        version, *lines = stream.read().decode("utf-8").splitlines()
    if version != "v1":
        raise SparkOutputError(f"unsupported {METADATA_DIR} version in {path.rsplit('/', 1)[-1]}")
    return [json.loads(line) for line in lines if line.strip()]


def committed_files(filesystem: pafs.FileSystem, root: str) -> list[str]:
    """List committed data files, relative to `root`, in the order Spark wrote them.

    Spark writes one log per batch and regularly merges them into `<batch>.compact`, which holds every
    earlier entry. The old logs stay for a while, so only logs newer than the last compact file count.
    """
    for attempt in range(3):
        logs: dict[int, str] = {}
        compact = -1
        for info in filesystem.get_file_info(pafs.FileSelector(f"{root}/{METADATA_DIR}", allow_not_found=True)):
            number = info.base_name.removesuffix(COMPACT_SUFFIX)
            if not (number.isascii() and number.isdecimal()):
                continue  # checksum and temporary files
            batch = int(number)
            if info.base_name.endswith(COMPACT_SUFFIX):
                compact = max(compact, batch)
                logs[batch] = info.path
            else:
                logs.setdefault(batch, info.path)
        if not logs:
            raise NotStartedError(f"no committed batch in {METADATA_DIR}; is this the --output of streaming.pipeline?")
        wanted = range(max(compact, 0), max(logs) + 1)
        if any(batch not in logs for batch in wanted):
            raise SparkOutputError(f"{METADATA_DIR} is incomplete: some batch logs are missing")
        try:
            entries = [entry for batch in wanted for entry in _log_entries(filesystem, logs[batch])]
            break
        except FileNotFoundError:  # Spark removed an old log between listing and reading
            if attempt == 2:
                raise

    files: dict[str, None] = {}
    for entry in entries:
        # Absolute URI at write time; the last two parts are `<partition>/<file>`.
        relative = "/".join(unquote(urlsplit(entry["path"]).path).split("/")[-2:])
        if entry.get("action", "add") == "delete":
            files.pop(relative, None)
        elif not entry.get("isDir"):
            files[relative] = None
    return list(files)


def split_routes(files: list[str]) -> tuple[list[str], list[str]]:
    """Return candidate files and review files. Without a candidate rule Spark partitions by `status`."""
    if any(not name.startswith("route=") for name in files):
        raise SparkOutputError("the Parquet has no `route`; run streaming.pipeline with --candidate-rule")
    return ([name for name in files if name.startswith("route=candidate/")],
            [name for name in files if name.startswith("route=review/")])


def count_rows(filesystem: pafs.FileSystem, root: str, files: list[str]) -> int:
    total = 0
    for name in files:
        with filesystem.open_input_file(f"{root}/{name}") as source:
            total += pq.ParquetFile(source).metadata.num_rows
    return total


def read_candidates(filesystem: pafs.FileSystem, root: str, name: str) -> Iterator[dict[str, Any]]:
    """Yield the event fields of each row with `is_candidate`."""
    with filesystem.open_input_file(f"{root}/{name}") as source:
        parquet = pq.ParquetFile(source)
        missing = {"event", "is_candidate"} - set(parquet.schema_arrow.names)
        if missing:
            raise SparkOutputError(f"{name} has no column {', '.join(sorted(missing))}")
        for batch in parquet.iter_batches(batch_size=200, columns=["is_candidate", *(f"event.{f}" for f in EVENT_FIELDS)]):
            for row in batch.to_pylist():
                if row["is_candidate"]:
                    yield row["event"] or {}
