"""Reuse the dataset scope and masking rules on Spark workers."""

import importlib
import json
import re

from crawler.tiki_crawler.schema import POST_FIELDS

scope = importlib.import_module("dataset.scripts.2_filter_scope")
masking = importlib.import_module("dataset.scripts.4_anonymize")

# The flat crawler format is shared by Facebook and Tiki. The Post Event
# contract is for inference and deliberately excludes annotations.
TEXT_FIELDS = tuple(
    field for field in POST_FIELDS
    if field not in {"comments", "likes", "shares", "label", "product_category"}
) + ("search_keyword",)
COUNT_FIELDS = ("comments", "likes", "shares")
# Kept verbatim: IDs, paths and URLs hold digit runs that the phone regex could
# corrupt. Every other string, including unknown fields, is masked.
UNMASKED_FIELDS = frozenset({
    "post_id", "platform", "post_date", "media_path", "post_url", "evidence_url", "label",
})
ECOMMERCE_SOURCES = ("tiki", "shopee", "lazada", "tiktokshop")
UNKNOWN_SOURCE = "không xác định"


def json_value(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def string_value(value):
    if value is None or isinstance(value, str):
        return value
    return json_value(value)


def _is_path_list(value):
    return isinstance(value, list) and bool(value) and all(isinstance(p, str) and p.strip() for p in value)


def media_refs(value):
    """Paths in a stored `media_path`, with True for a web URL.

    The column holds one path, or a JSON array when the crawler gave a list. Only
    list entries can be URLs: a single string keeps its original meaning.
    """
    if value.startswith("["):
        try:
            paths = json.loads(value)
        except ValueError:
            paths = None
        if _is_path_list(paths):
            return [(path, path.lower().startswith(("http://", "https://"))) for path in paths]
    return [(value, False)]


def source_of(platform):
    """Deduplication scope: all Facebook crawlers together, any other platform on its own."""
    if platform is None or not platform.strip():
        return UNKNOWN_SOURCE
    name = platform.strip().lower().replace("_", "").replace("-", "").replace(" ", "")
    if name in {"facebook", "facebookads", "facebookfeed", "facebookreel"}:
        return "facebook"
    if name in ECOMMERCE_SOURCES:
        return name
    return platform.strip().lower()


def content_key(text):
    """Exactly the key used by script 3, including Unicode whitespace."""
    return re.sub(r"\s+", " ", text).strip().lower()


def _reject_constant(value):
    raise ValueError("invalid JSON constant")


def parse_line(line, input_index, source_file, line_number):
    """Return checked metadata and the payload for subsequent batch stages."""
    result = {
        "input_index": input_index, "source_file": source_file,
        "line_number": line_number, "check_error": None, "source": UNKNOWN_SOURCE,
    }
    try:
        if line_number == 1:
            line = line.removeprefix("\ufeff")
        record = json.loads(line, parse_constant=_reject_constant)
        if not isinstance(record, dict):
            result["check_error"] = "expected_json_object"
            return result
        payload = json_value(record)
        payload.encode("utf-8")
    except (ValueError, UnicodeError, RecursionError):
        result["check_error"] = "malformed_json_or_unicode"
        return result

    post_id = record.get("post_id")
    result.update({
        "post_id": post_id if isinstance(post_id, str) else None,
        "platform": string_value(record.get("platform")),
        "label": string_value(record.get("label")),
        "label_json": json_value(record["label"]) if record.get("label") is not None else None,
    })
    result["source"] = source_of(result["platform"])
    if not isinstance(post_id, str) or not post_id.strip():
        result["check_error"] = "invalid_post_id"
    elif record.get("post_text") is not None and not isinstance(record["post_text"], str):
        result["check_error"] = "invalid_post_text"
    elif record.get("media_path") is not None and not (
            isinstance(record["media_path"], str) or _is_path_list(record["media_path"])):
        result["check_error"] = "invalid_media_path"
    elif record.get("platform") is not None and not isinstance(record["platform"], str):
        result["check_error"] = "invalid_platform"
    if result["check_error"]:
        return result

    result.update({field: string_value(record.get(field)) for field in TEXT_FIELDS})
    for field in COUNT_FIELDS:
        value = record.get(field)
        result[field] = value if type(value) is int and -(2**63) <= value < 2**63 else None
    result["product_category"] = string_value(record.get("product_category"))
    result["record_json"] = payload
    return result


def scope_result(text, media_path):
    record = {"post_text": text, "media_path": media_path}
    reason = scope.reject_reason(record)
    return reason, None if reason else scope.category(text)


def _mask(value):
    if isinstance(value, str):
        return masking.anonymize(value)[0]
    if isinstance(value, list):
        return [_mask(item) for item in value]
    if isinstance(value, dict):
        return {key: _mask(item) for key, item in value.items()}
    return value


def anonymized_record(payload, category):
    """Mask with script 4. Mask counts cover post_text only, as in that script."""
    record = json.loads(payload)
    text, counts = masking.anonymize(record["post_text"])
    record = {key: value if key in UNMASKED_FIELDS else _mask(value) for key, value in record.items()}
    record["post_text"] = text
    record["product_category"] = category
    return (
        json_value(record), counts.get("[SĐT]", 0), counts.get("[EMAIL]", 0), counts.get("[ZALO]", 0),
        *(string_value(record.get(field)) for field in TEXT_FIELDS),
    )
