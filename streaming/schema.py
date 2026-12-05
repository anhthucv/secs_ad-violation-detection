"""Parse crawler JSONL before Spark projects it into a DataFrame."""

import json
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any


# Annotation values are always null in the crawler output. Their populated
# types have not been defined, so preserve them without imposing a type.
OPTIONAL_FIELD_TYPES = {
    "platform": str,
    "post_date": str,
    "media_path": str,
    "post_url": str,
    "comments": int,
    "likes": int,
    "shares": int,
    "product_category": str,
    "claim_text": object,
    "claim_type": object,
    "evidence_url": object,
    "evidence_excerpt": object,
    "label": object,
    "annotator": object,
    "annotation_reason": object,
    "review_status": str,
    "search_keyword": str,
}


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

    for field in ("post_id", "post_text"):
        if field not in data:
            return InvalidRecord(raw_json, "missing_required_field", field)
        if not isinstance(data[field], str):
            return InvalidRecord(raw_json, "invalid_field_type", field)

    if not data["post_id"].strip():
        return InvalidRecord(raw_json, "blank_post_id", "post_id")

    for field, expected_type in OPTIONAL_FIELD_TYPES.items():
        value = data.get(field)
        if value is not None and expected_type is not object and type(value) is not expected_type:
            return InvalidRecord(raw_json, "invalid_field_type", field)

    # Escaped lone surrogates can pass JSON parsing but cannot be projected
    # losslessly into Spark's UTF-8 string columns.
    for field in ("post_id", "post_text", *OPTIONAL_FIELD_TYPES):
        value = data.get(field)
        if isinstance(value, str) and OPTIONAL_FIELD_TYPES.get(field) is not object:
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
