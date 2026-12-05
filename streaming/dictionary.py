"""Read a bounded, versioned enrichment snapshot once on the Spark driver."""

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from streaming.normalization import validate_replacements
from streaming.phrases import compile_phrases

MAX_BYTES = 256 * 1024


@dataclass(frozen=True)
class Snapshot:
    version: str
    digest: str
    replacements: dict[str, str]
    phrases: tuple


def snapshot_key(version: str) -> str:
    if not isinstance(version, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", version):
        raise ValueError("invalid dictionary version")
    return f"vietregguard:dictionary:{version}"


def parse_snapshot(payload: bytes, expected_version: str | None = None) -> Snapshot:
    if len(payload) > MAX_BYTES:
        raise ValueError("dictionary snapshot too large")
    data = json.loads(payload.decode("utf-8"))
    if not isinstance(data, dict) or not {"version", "teencode", "phrases"} <= data.keys():
        raise ValueError("dictionary requires version, teencode and phrases")
    version = data["version"]
    snapshot_key(version)
    if expected_version is not None and version != expected_version:
        raise ValueError("dictionary version does not match requested version")
    return Snapshot(
        version,
        hashlib.sha256(payload).hexdigest(),
        validate_replacements(data["teencode"]),
        compile_phrases(data["phrases"]),
    )


def file_payload(path: Path) -> bytes:
    with path.open("rb") as source:
        return source.read(MAX_BYTES + 1)


def redis_snapshot(version: str) -> Snapshot:
    import redis

    key = snapshot_key(version)
    url = os.environ.get("VIETREGGUARD_REDIS_URL")
    if not url:
        raise ValueError("VIETREGGUARD_REDIS_URL is required")
    try:
        with redis.Redis.from_url(url, socket_connect_timeout=2, socket_timeout=2) as client:
            payload = client.getrange(key, 0, MAX_BYTES)
    except (redis.RedisError, ValueError, TypeError):
        raise RuntimeError("Redis dictionary is unavailable or configuration is invalid") from None
    if not payload:
        raise ValueError("requested dictionary snapshot not found in Redis")
    return parse_snapshot(payload, version)


def seed_snapshot(path: Path) -> str:
    import redis

    payload = file_payload(path)
    snapshot = parse_snapshot(payload)
    key = snapshot_key(snapshot.version)
    url = os.environ.get("VIETREGGUARD_REDIS_URL")
    if not url:
        raise ValueError("VIETREGGUARD_REDIS_URL is required")
    try:
        with redis.Redis.from_url(url, socket_connect_timeout=2, socket_timeout=2) as client:
            if not client.set(key, payload, nx=True) and client.getrange(key, 0, MAX_BYTES) != payload:
                raise RuntimeError("dictionary version already exists with different contents")
    except (redis.RedisError, ValueError, TypeError):
        raise RuntimeError("Redis seed failed or configuration is invalid") from None
    return snapshot.version


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Seed an immutable VietRegGuard snapshot into Redis.")
    parser.add_argument("dictionary", type=Path)
    args = parser.parse_args()
    print("Seeded dictionary", seed_snapshot(args.dictionary))
