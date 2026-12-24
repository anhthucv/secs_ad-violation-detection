"""MinIO (`s3://`) and local filesystem media helpers for Stage 3 workers."""

from __future__ import annotations

import os
import tempfile
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlparse

IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})
VIDEO_EXTS = frozenset({".mp4", ".mov", ".webm", ".mkv", ".avi"})


def parse_s3_uri(uri: str) -> tuple[str, str]:
    """Return `(bucket, key)` for an `s3://bucket/key` URI."""
    parsed = urlparse(uri.strip())
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.lstrip("/"):
        raise ValueError(f"Invalid S3 URI: {uri!r}")
    return parsed.netloc, parsed.path.lstrip("/")


def infer_media_type(path_or_uri: str) -> str:
    """Infer `'image'`, `'video'`, or `'other'` from a file extension."""
    ext = Path(path_or_uri.replace("\\", "/")).suffix.lower()
    if ext in VIDEO_EXTS:
        return "video"
    if ext in IMAGE_EXTS:
        return "image"
    return "other"


def extract_media_items(post: dict[str, Any]) -> list[dict[str, str]]:
    """Normalize media descriptors preferring `media_items` -> `media_uri` -> `media_path`."""
    items: list[dict[str, str]] = []
    seen_paths: set[str] = set()

    raw_items = post.get("media_items")
    if isinstance(raw_items, list):
        for entry in raw_items:
            if not isinstance(entry, dict):
                continue
            path = str(entry.get("path") or "").strip()
            if not path or path in seen_paths:
                continue
            mtype = str(entry.get("type") or "").strip().lower()
            if mtype not in ("image", "video"):
                mtype = infer_media_type(path)
            seen_paths.add(path)
            items.append({"type": mtype, "path": path})
    if items:
        return items

    for key in ("media_uri", "media_path"):
        val = post.get(key)
        if isinstance(val, str):
            path = val.strip()
            if path and path != "None":
                return [{"type": infer_media_type(path), "path": path}]

    return items


@lru_cache(maxsize=4)
def _s3_client(endpoint: str, access_key: str, secret_key: str) -> Any:
    try:
        import boto3
    except ImportError as exc:  # pragma: no cover - runtime dependency on server
        raise RuntimeError(
            "boto3 is required to download s3:// media from MinIO. Install ai/stage3/requirements.txt."
        ) from exc
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
    )


def resolve_minio_config(
    *,
    endpoint: str | None = None,
    access_key: str | None = None,
    secret_key: str | None = None,
) -> tuple[str, str, str]:
    ep = (endpoint or os.environ.get("VIETREGGUARD_MINIO_ENDPOINT") or "http://127.0.0.1:9000").strip()
    ak = (access_key or os.environ.get("AWS_ACCESS_KEY_ID") or os.environ.get("MINIO_ROOT_USER") or "").strip()
    sk = (secret_key or os.environ.get("AWS_SECRET_ACCESS_KEY") or os.environ.get("MINIO_ROOT_PASSWORD") or "").strip()
    return ep, ak, sk


@contextmanager
def fetch_media_file(
    uri_or_path: str,
    *,
    base_dir: Path | None = None,
    endpoint: str | None = None,
    access_key: str | None = None,
    secret_key: str | None = None,
) -> Iterator[Path]:
    """Yield a readable local `Path` for an `s3://` URI or local path, cleaning temp files after use."""
    raw = uri_or_path.strip()
    if raw.startswith("s3://"):
        bucket, key = parse_s3_uri(raw)
        ep, ak, sk = resolve_minio_config(endpoint=endpoint, access_key=access_key, secret_key=secret_key)
        client = _s3_client(ep, ak, sk)
        suffix = Path(key).suffix or ".bin"
        tmp = tempfile.NamedTemporaryFile(prefix="stage3_media_", suffix=suffix, delete=False)
        tmp_path = Path(tmp.name)
        tmp.close()
        try:
            client.download_file(bucket, key, str(tmp_path))
            yield tmp_path
        finally:
            tmp_path.unlink(missing_ok=True)
        return

    norm_path = Path(raw.replace("\\", "/"))
    local_path = norm_path if norm_path.is_absolute() or base_dir is None else (base_dir / norm_path)
    if not local_path.is_file():
        raise FileNotFoundError(f"Local media file not found: {local_path}")
    yield local_path
