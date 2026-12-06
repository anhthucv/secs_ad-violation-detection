"""Data Adapter (DATA-01): bản ghi posts.jsonl của crawler -> Post Event v0.2.0 (contracts/post-event.schema.json).

Chỉ chép các trường có trong hợp đồng (danh sách trắng), nên nhãn Ground Truth (label, claim_*, evidence_*,
annotator, review_status...), search_keyword và product_category không bao giờ lọt vào event.
"""
from datetime import datetime
import re
from pathlib import PurePosixPath
from urllib.parse import urlparse

SCHEMA_VERSION = "0.2.0"
VIDEO_EXT = {".mp4", ".mov", ".webm", ".mkv"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
TEXT_FIELDS = ("platform", "publisher_id", "publisher_name")
TIMESTAMP_FIELDS = ("post_date", "crawled_at")
URL_FIELDS = ("post_url", "publisher_url", "landing_page_url")
# crawler ghi likes/comments/shares; hợp đồng dùng *_count
COUNT_FIELDS = {"like_count": "likes", "comment_count": "comments", "share_count": "shares", "view_count": "views"}
_TZ_RE = re.compile(r"(Z|[+-]\d{2}:\d{2})$")


def _text(value):
    return value.strip() if isinstance(value, str) and value.strip() not in ("", "None") else None


def _timestamp(value):
    """Chỉ giữ date-time ISO-8601 có múi giờ (Z hoặc ±HH:MM); thiếu múi giờ thì bỏ theo hợp đồng."""
    raw = _text(value)
    if not raw or not _TZ_RE.search(raw):
        return None
    try:
        datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return raw
    except ValueError:
        return None


def _uri(value):
    """Chỉ giữ URI tuyệt đối (có scheme và netloc)."""
    raw = _text(value)
    if not raw:
        return None
    parsed = urlparse(raw)
    return raw if parsed.scheme and parsed.netloc else None


def _count(value):
    """Số nguyên >= 0, hoặc None khi thiếu: hợp đồng yêu cầu bỏ trường, không ghi null."""
    if isinstance(value, str):
        value = int(value) if value.strip().isdigit() else None
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _media_item(path, uri_prefix):
    path = path.replace("\\", "/")  # crawler chạy trên Windows
    kind = PurePosixPath(path).suffix.lower()
    if kind in VIDEO_EXT:
        kind = "video"
    elif kind in IMAGE_EXT:
        kind = "image"
    else:
        raise ValueError(f"không xác định được loại media: {path}")
    target = f"{uri_prefix.rstrip('/')}/{PurePosixPath(path).name}" if uri_prefix else path
    return {"type": kind, "path": target}


def to_post_event(row, *, event_id, replay_run_id, ingested_at, media_uri_prefix=None):
    """event_id, replay_run_id, ingested_at do Replay Producer cấp. media_uri_prefix, ví dụ "s3://posts-media/",
    thay thư mục cục bộ của crawler khi media đã lên MinIO (8.13). Bài lỗi (không có chữ, media lạ) -> ValueError.

    shortcut: một media_path mỗi bài nên content_type chỉ ra text/text_image/text_video; nâng cấp khi crawler lấy nhiều media.
    """
    post_id, post_text = _text(row.get("post_id")), _text(row.get("post_text"))
    if not post_id or not post_text:
        raise ValueError("thiếu post_id hoặc post_text")
    path = _text(row.get("media_path"))
    media_items = [_media_item(path, media_uri_prefix)] if path else []
    event = {
        "schema_version": SCHEMA_VERSION,
        "event_id": event_id,
        "replay_run_id": replay_run_id,
        "post_id": post_id,
        "post_text": post_text,
        "content_type": f"text_{media_items[0]['type']}" if media_items else "text",
        "media_items": media_items,
        "ingested_at": ingested_at,
    }
    if ":" in post_id:  # "facebookads:123" -> ID gốc trên nền tảng
        src_id = _text(post_id.split(":", 1)[1])
        if src_id:
            event["source_post_id"] = src_id
    event.update({k: v for k in TEXT_FIELDS if (v := _text(row.get(k)))})
    event.update({k: v for k in TIMESTAMP_FIELDS if (v := _timestamp(row.get(k)))})
    event.update({k: v for k in URL_FIELDS if (v := _uri(row.get(k)))})
    event.update({k: v for k, src in COUNT_FIELDS.items() if (v := _count(row.get(src, row.get(k)))) is not None})
    return event
