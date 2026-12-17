"""Parse Post Event v0.2.0 (contracts/post-event.schema.json) before Spark projects it into a DataFrame."""

import json
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any


SCHEMA_VERSION = "0.2.0"
REQUIRED_FIELD_TYPES = {
    "schema_version": str,
    "event_id": str,
    "replay_run_id": str,
    "post_id": str,
    "post_text": str,
    "content_type": str,
    "media_items": list,
    "ingested_at": str,
}
OPTIONAL_FIELD_TYPES = {
    "source_post_id": str,
    "platform": str,
    "post_date": str,
    "post_url": str,
    "publisher_id": str,
    "publisher_name": str,
    "publisher_url": str,
    "like_count": int,
    "comment_count": int,
    "share_count": int,
    "view_count": int,
    "landing_page_url": str,
    "crawled_at": str,
}
EVENT_FIELD_TYPES = {**REQUIRED_FIELD_TYPES, **OPTIONAL_FIELD_TYPES}
MEDIA_TYPES = ("image", "video")
# Ground Truth and AI outputs must never reach inference (contract propertyNames).
FORBIDDEN_FIELDS = frozenset({
    "media_paths", "ground_truth", "claim_text", "claim_type", "claim_source", "evidence_url",
    "evidence_excerpt", "evidence_type", "regulation_reference", "label", "annotator",
    "annotation_reason", "review_status", "prediction", "predictions", "checks", "inference_status",
})


@dataclass(frozen=True)
class ParsedRecord:
    raw_json: str | bytes
    data: dict[str, Any]


@dataclass(frozen=True)
class InvalidRecord:
    raw_json: str | bytes
    reason: str
    field: str | None = None


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"{value} is not a JSON constant")


def _valid_media_item(item) -> bool:
    return (
        isinstance(item, dict) and item.keys() == {"type", "path"} and item["type"] in MEDIA_TYPES
        and isinstance(item["path"], str) and bool(item["path"])
    )


def parse_record(raw_json: str | bytes) -> ParsedRecord | InvalidRecord:
    """Parse one line, retaining the original text or bytes on either outcome."""
    try:
        payload = raw_json.decode("utf-8") if isinstance(raw_json, bytes) else raw_json
    except UnicodeDecodeError:
        return InvalidRecord(raw_json, "invalid_utf8")

    try:
        data = json.loads(payload, parse_constant=_reject_json_constant)
    except (ValueError, RecursionError):
        return InvalidRecord(raw_json, "malformed_json")

    if not isinstance(data, dict):
        return InvalidRecord(raw_json, "expected_json_object")

    if forbidden := FORBIDDEN_FIELDS & data.keys():
        return InvalidRecord(raw_json, "forbidden_field", min(forbidden))

    for field, expected_type in EVENT_FIELD_TYPES.items():
        if field not in data:
            if field in REQUIRED_FIELD_TYPES:
                return InvalidRecord(raw_json, "missing_required_field", field)
            continue
        value = data[field]
        if type(value) is not expected_type:
            return InvalidRecord(raw_json, "invalid_field_type", field)
        if (expected_type is str and not value) or (expected_type is int and value < 0):
            return InvalidRecord(raw_json, "invalid_field_value", field)

    if data["schema_version"] != SCHEMA_VERSION:
        return InvalidRecord(raw_json, "unsupported_schema_version", "schema_version")
    if not data["post_id"].strip():
        return InvalidRecord(raw_json, "blank_post_id", "post_id")
    if not all(map(_valid_media_item, data["media_items"])):
        return InvalidRecord(raw_json, "invalid_media_item", "media_items")
    kinds = {item["type"] for item in data["media_items"]}
    if data["content_type"] != "_".join(["text", *(kind for kind in MEDIA_TYPES if kind in kinds)]):
        return InvalidRecord(raw_json, "content_type_mismatch", "content_type")

    # Escaped lone surrogates can pass JSON parsing but cannot be projected
    # losslessly into Spark's UTF-8 string columns.
    texts = [(field, data[field]) for field, kind in EVENT_FIELD_TYPES.items() if kind is str and field in data]
    texts += [("media_items", item["path"]) for item in data["media_items"]]
    for field, value in texts:
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            return InvalidRecord(raw_json, "invalid_unicode", field)

    return ParsedRecord(raw_json, data)


def split_records(
    lines: Iterable[str | bytes],
) -> tuple[list[ParsedRecord], list[InvalidRecord]]:
    """Separate a finite batch of JSONL lines without stopping at bad records."""
    valid = []
    invalid = []
    for line in lines:
        result = parse_record(line)
        if isinstance(result, ParsedRecord):
            valid.append(result)
        else:
            invalid.append(result)
    return valid, invalid
