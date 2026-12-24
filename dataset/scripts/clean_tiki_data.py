"""Clean and merge Tiki crawler posts, metadata events, and OCR outputs.

Produces analysis-ready, pipeline-compatible JSONL files without modifying raw inputs:
  1. tiki_cleaned_merged.jsonl      - all 1,000 merged & OCR-cleaned records
  2. tiki_cleaned_dedup.jsonl       - deduplicated records (exact post_text dedup)
  3. tiki_cleaned_dedup_anon.jsonl  - deduplicated + PII-anonymized (preserving legal IDs)
  4. tiki_clean_report.json         - audit stats and before/after OCR samples
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import unicodedata
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = REPO_ROOT.parent

DEFAULT_POSTS = WORKSPACE_ROOT / "project" / "data" / "tiki_posts.jsonl"
DEFAULT_EVENTS = WORKSPACE_ROOT / "project" / "data" / "tiki_events.jsonl"
DEFAULT_OCR_DIR = REPO_ROOT / "data" / "data_tiki"
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "data_tiki" / "cleaned"

_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".gif")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u200e\u200f\ufeff]")

# Tiki promotional badges and cart/voucher overlays that are not product claims.
_BANNER_PATTERNS = (
    r"tiki\s*trading",
    r"tiki\s*now",
    r"tikinow",
    r"tiki\s*pro",
    r"tiki\s*official",
    r"^(?:member|gold|diamond|silver|platinum)\W*$",
    r"^tối\s*đa\s*\d+k\W*$",
    r"^(?:cho\s+)?đơn\s*(?:hàng\s*)?từ\s*\d+k\W*$",
    r"^(?:giảm|tặng)\s*\d+%?\W*$",
    r"^(?:giảm|tặng)\s*\d+k\W*$",
    r"voucher",
    r"số\s*lượng\s*quà.*có\s*hạn",
    r"quà\s*tặng\s*hiển\s*thị\s*trong\s*giỏ\s*hàng",
    r"vui\s*lòng\s*kiểm\s*tra\s*trong\s*giỏ\s*hàng",
    r"trước\s*khi\s*thanh\s*toán",
    r"^từ\s*\d{1,2}\s*[-–.]?\s*\d{1,2}\.\d{1,2}\W*$",
    r"^(?:freeship|miễn\s*phí\s*vận\s*chuyển)\W*$",
    r"^quà\s*tặng\s*kèm\W*$",
)
_BANNER_RE = re.compile("|".join(_BANNER_PATTERNS), re.IGNORECASE)

# Legal, certification, dosage, and medical claim signals that must never be dropped.
_PROTECTED_RE = re.compile(
    r"(?:đksp|dksp|cbsp|tccs|công\s*bố|cục\s*an\s*toàn|bộ\s*y\s*tế|"
    r"gmp|fda|who|iso\s*\d|haccp|spf\s*\d|pa\+|100%|"
    r"chữa|điều\s*trị|phòng\s*ngừa|ung\s*thư|viêm|hỗ\s*trợ|giảm|tăng|ngăn\s*ngừa|trẻ\s*hóa|"
    r"vitamin|collagen|omega|canxi|glucosamine|paracetamol|probiotic|men\s*vi\s*sinh|"
    r"\d+\s*(?:mg|ml|mcg|iu|g|viên|gói|chai|tuýp|lọ|mmhg|%))",
    re.IGNORECASE,
)

_SHORT_NOISE_WHITELIST = frozenset({"ce", "ph", "ha", "uv", "zn", "fe", "b1", "b2", "b6", "d3", "k2"})
_CONSONANT_RUN_RE = re.compile(r"[bcdfghjklmnpqrstvwxz]{5,}", re.IGNORECASE)
_IMPOSSIBLE_DOUBLE_RE = re.compile(r"(?:kk|hh|qq|jj|ww|yy|vv)", re.IGNORECASE)
_VN_TONE_NORMALIZE = (
    ("oà", "òa"), ("oá", "óa"), ("oả", "ỏa"), ("oã", "õa"), ("oạ", "ọa"),
    ("oè", "òe"), ("oé", "óe"), ("oẻ", "ỏe"), ("oẽ", "õe"), ("oẹ", "ọe"),
    ("uỳ", "ùy"), ("uý", "úy"), ("uỷ", "ủy"), ("uỹ", "ũy"), ("uỵ", "ụy"),
)

_DKSP_RE = re.compile(r"\b\d{2,6}/\d{4}/(?:ĐKSP|DKSP|ATTP-XNCB|XNCB|ĐKCB|DKCB)\b", re.IGNORECASE)
_CBSP_RE = re.compile(r"(?:số\s*)?(?:cbsp|công\s*bố|tccs)\s*[:.]?\s*[A-Z0-9/\-.:]{4,}", re.IGNORECASE)
_CERT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("FDA", re.compile(r"\bfda\b", re.I)),
    ("CE", re.compile(r"\bce\b", re.I)),
    ("GMP-WHO", re.compile(r"\bgmp[\s\-]*who\b", re.I)),
    ("GMP", re.compile(r"\bgmp\b", re.I)),
    ("ISO", re.compile(r"\biso\s*\d*", re.I)),
    ("HACCP", re.compile(r"\bhaccp\b", re.I)),
    ("Bộ Y tế", re.compile(r"bộ\s*y\s*tế", re.I)),
    ("Cục ATTP", re.compile(r"cục\s*(?:an\s*toàn\s*thực\s*phẩm|attp)", re.I)),
    ("BHS", re.compile(r"\bbhs\b", re.I)),
    ("ESH", re.compile(r"\besh(?:[\-\s]*ip2|100)?\b", re.I)),
)

# Same PII regexes as dataset/scripts/4_anonymize.py.
_PHONE_RE = re.compile(r"(?<!\d)(?:\(?\+?\(?84\)?|0)(?:[\s.\-]?\d){9,10}(?!\d)")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_ZALO_RE = re.compile(r"(?:https?://)?zalo\.me/\S+", re.I)


class _HTMLStripper(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"p", "br", "li", "div", "tr"}:
            self.parts.append(" ")

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def strip_html(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    parser = _HTMLStripper()
    parser.feed(value)
    return normalize_text_field(unescape("".join(parser.parts)))


def normalize_text_field(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    text = value.encode("utf-8", "ignore").decode("utf-8")
    text = unicodedata.normalize("NFC", text)
    text = _ZERO_WIDTH_RE.sub("", text).replace("\r\n", "\n").replace("\r", "\n")
    lines = [" ".join(line.split()) for line in text.split("\n")]
    collapsed: list[str] = []
    prev_empty = False
    for line in lines:
        if not line:
            if collapsed and not prev_empty:
                collapsed.append("")
            prev_empty = True
        else:
            collapsed.append(line)
            prev_empty = False
    while collapsed and not collapsed[-1]:
        collapsed.pop()
    return "\n".join(collapsed)


def _fold_single_chars(text: str) -> str:
    """NFKC per character preserving exact string length for PII span replacement."""
    out: list[str] = []
    for ch in text:
        norm = unicodedata.normalize("NFKC", ch)
        out.append(norm if len(norm) == 1 else ch)
    return "".join(out)


def anonymize_text(text: str) -> tuple[str, dict[str, int]]:
    if not text:
        return "", {}
    folded = _fold_single_chars(text)
    spans = [
        (m.start(), m.end(), tag)
        for rx, tag in ((_ZALO_RE, "[ZALO]"), (_EMAIL_RE, "[EMAIL]"), (_PHONE_RE, "[SĐT]"))
        for m in rx.finditer(folded)
    ]
    out: list[str] = []
    pos = 0
    counts: dict[str, int] = {}
    for start, end, tag in sorted(spans):
        if start < pos:
            continue
        out.append(text[pos:start])
        out.append(tag)
        pos = end
        counts[tag] = counts.get(tag, 0) + 1
    out.append(text[pos:])
    return "".join(out), counts


def _is_garbled_word(word: str) -> bool:
    alpha = re.sub(r"[^A-Za-zÀ-ỹ]", "", word)
    if alpha:
        if _CONSONANT_RUN_RE.search(alpha):
            return True
        if len(alpha) >= 5 and _IMPOSSIBLE_DOUBLE_RE.search(alpha):
            return True
        lower_to_upper = sum(1 for a, b in zip(alpha, alpha[1:]) if a.islower() and b.isupper())
        if len(alpha) >= 6 and lower_to_upper >= 2:
            vowels = sum(1 for ch in alpha.lower() if ch in "aeiouyáàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵ")
            if vowels / len(alpha) < 0.28:
                return True
    for part in re.split(r"[-./]", word):
        if len(part) >= 6 and any(c.isdigit() for c in part) and any(c.isalpha() for c in part):
            transitions = sum(
                1
                for a, b in zip(part, part[1:])
                if (a.isdigit() and b.isalpha()) or (a.isalpha() and b.isdigit())
            )
            if transitions >= 2:
                return True
    return False


def _dedup_key(line: str) -> str:
    folded = unicodedata.normalize("NFKC", line).lower()
    for old, new in _VN_TONE_NORMALIZE:
        folded = folded.replace(old, new)
    return re.sub(r"[\W_]+", " ", folded).strip()


def clean_ocr_text(raw_text: str) -> tuple[str, dict[str, int]]:
    """Clean one OCR channel line-by-line while protecting medical/legal signals."""
    stats = {
        "raw_lines": 0,
        "kept_lines": 0,
        "removed_banner": 0,
        "removed_short_noise": 0,
        "removed_garbled": 0,
        "removed_duplicate": 0,
    }
    normalized = normalize_text_field(raw_text)
    if not normalized:
        return "", stats

    kept: list[str] = []
    seen_keys: set[str] = set()
    for raw_line in normalized.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        stats["raw_lines"] += 1

        if _BANNER_RE.search(line):
            stats["removed_banner"] += 1
            continue

        protected = bool(_PROTECTED_RE.search(line))
        if not protected:
            alnum_only = re.sub(r"[^0-9A-Za-zÀ-ỹ]", "", line)
            if (len(line) <= 2 or len(alnum_only) <= 2) and alnum_only.lower() not in _SHORT_NOISE_WHITELIST:
                stats["removed_short_noise"] += 1
                continue

            alnum_ratio = sum(c.isalnum() for c in line) / len(line)
            if len(line) >= 4 and alnum_ratio < 0.45:
                stats["removed_garbled"] += 1
                continue

            words = line.split()
            if len(line) >= 5 and words:
                garbled_words = sum(1 for w in words if _is_garbled_word(w))
                if garbled_words / len(words) >= 0.5:
                    stats["removed_garbled"] += 1
                    continue

        key = _dedup_key(line)
        if not key or key in seen_keys:
            stats["removed_duplicate"] += 1
            continue
        seen_keys.add(key)
        kept.append(line)

    stats["kept_lines"] = len(kept)
    return "\n".join(kept), stats


def merge_ocr_channels(
    gallery_clean: str,
    description_clean: str,
    video_clean: str,
) -> tuple[str, int]:
    """Merge cleaned OCR channels with cross-channel line deduplication."""
    merged: list[str] = []
    seen: set[str] = set()
    cross_dups = 0
    for channel in (gallery_clean, description_clean, video_clean):
        if not channel:
            continue
        for line in channel.split("\n"):
            key = _dedup_key(line)
            if not key:
                continue
            if key in seen:
                cross_dups += 1
                continue
            seen.add(key)
            merged.append(line)
    return "\n".join(merged), cross_dups


def extract_regulatory_hints(post_text: str, ocr_text: str) -> dict[str, list[str]]:
    combined = f"{post_text}\n{ocr_text}"
    dksp = list(dict.fromkeys(m.group(0) for m in _DKSP_RE.finditer(combined)))
    cbsp = list(dict.fromkeys(" ".join(m.group(0).split()) for m in _CBSP_RE.finditer(combined)))
    certs = [name for name, rx in _CERT_PATTERNS if rx.search(combined)]
    return {
        "dksp_numbers": dksp,
        "cbsp_numbers": cbsp,
        "certifications": certs,
    }


def _normalize_local_media_paths(raw_media_path: Any) -> list[str]:
    if isinstance(raw_media_path, str):
        candidates = [raw_media_path]
    elif isinstance(raw_media_path, list):
        candidates = [item for item in raw_media_path if isinstance(item, str)]
    else:
        return []
    local: list[str] = []
    for item in candidates:
        cleaned = item.strip().replace("\\", "/")
        if not cleaned or cleaned == "None":
            continue
        if cleaned.lower().startswith(("http://", "https://")):
            continue
        if cleaned.lower().endswith(_IMAGE_EXTS):
            local.append(cleaned)
    return list(dict.fromkeys(local))


def _flatten_specifications(specs: Any) -> tuple[list[dict[str, Any]], dict[str, str]]:
    if not isinstance(specs, list):
        return [], {}
    cleaned_specs: list[dict[str, Any]] = []
    flat: dict[str, str] = {}
    for group in specs:
        if not isinstance(group, dict):
            continue
        attrs_out: list[dict[str, Any]] = []
        for attr in group.get("attributes") or []:
            if not isinstance(attr, dict):
                continue
            val = strip_html(attr.get("value")) if isinstance(attr.get("value"), str) else attr.get("value")
            entry = {**attr, "value": val}
            attrs_out.append(entry)
            key = attr.get("name") or attr.get("code")
            if isinstance(key, str) and key.strip() and isinstance(val, str) and val.strip():
                flat[key.strip()] = val.strip()
        cleaned_specs.append({**group, "attributes": attrs_out})
    return cleaned_specs, flat


def _load_jsonl_by_post_id(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_no, raw_line in enumerate(handle, 1):
            if not raw_line.strip():
                continue
            obj = json.loads(raw_line)
            post_id = obj["post"]["post_id"] if "post" in obj and isinstance(obj["post"], dict) else obj["post_id"]
            if post_id in records:
                raise ValueError(f"Duplicate post_id {post_id!r} in {path}:{line_no}")
            records[post_id] = obj
    return records


def _load_error_counts(path: Path | None) -> dict[str, int]:
    if path is None or not path.is_file():
        return {}
    counts: collections.Counter[str] = collections.Counter()
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            obj = json.loads(line)
            pid = obj.get("post_id")
            if pid:
                counts[pid] += 1
    return dict(counts)


def _load_video_manifest_stats(path: Path | None) -> dict[str, dict[str, int]]:
    if path is None or not path.is_file():
        return {}
    stats: dict[str, dict[str, int]] = {}
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            obj = json.loads(line)
            pid = obj.get("post_id")
            if not pid:
                continue
            bucket = stats.setdefault(pid, {"ok": 0, "non_ok": 0})
            if obj.get("status") == "ok":
                bucket["ok"] += 1
            else:
                bucket["non_ok"] += 1
    return stats


def clean_and_merge(
    *,
    posts_path: Path,
    events_path: Path,
    ocr_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    posts_map = _load_jsonl_by_post_id(posts_path)
    events_map = _load_jsonl_by_post_id(events_path)
    ocr_map = _load_jsonl_by_post_id(ocr_dir / "ocr_aggregated.jsonl")

    post_ids = set(posts_map)
    event_ids = set(events_map)
    ocr_ids = set(ocr_map)
    if not (post_ids == event_ids == ocr_ids):
        raise ValueError(
            "1:1 join mismatch across posts/events/ocr: "
            f"posts-events={len(post_ids - event_ids)}, "
            f"posts-ocr={len(post_ids - ocr_ids)}, "
            f"ocr-posts={len(ocr_ids - post_ids)}"
        )

    error_counts = _load_error_counts(ocr_dir / "ocr_errors.jsonl")
    video_manifest_stats = _load_video_manifest_stats(ocr_dir / "video_frames_manifest.jsonl")

    merged_rows: list[dict[str, Any]] = []
    seen_texts: dict[str, str] = {}
    channel_totals = {
        ch: {
            "raw_lines": 0,
            "kept_lines": 0,
            "removed_banner": 0,
            "removed_short_noise": 0,
            "removed_garbled": 0,
            "removed_duplicate": 0,
            "raw_chars": 0,
            "clean_chars": 0,
        }
        for ch in ("gallery", "description", "video")
    }
    total_cross_dups = 0
    total_raw_combined_chars = 0
    total_clean_combined_chars = 0
    domain_counts: collections.Counter[str] = collections.Counter()
    category_counts: collections.Counter[str] = collections.Counter()
    reg_counts: collections.Counter[str] = collections.Counter()
    samples: list[dict[str, Any]] = []

    for pid in posts_map:
        post = posts_map[pid]
        event = events_map[pid]
        ocr = ocr_map[pid]
        prov = event.get("provenance") or {}
        meta = event.get("product_metadata") or {}

        post_text = normalize_text_field(post.get("post_text"))
        short_desc = normalize_text_field(meta.get("short_description"))
        title = normalize_text_field(meta.get("title") or ocr.get("title"))

        raw_gallery = ocr.get("gallery_ocr_text") or ""
        raw_desc = ocr.get("description_ocr_text") or ""
        raw_video = ocr.get("video_ocr_text") or ""
        raw_combined = ocr.get("combined_media_ocr_text") or ""

        clean_gallery, st_gallery = clean_ocr_text(raw_gallery)
        clean_desc, st_desc = clean_ocr_text(raw_desc)
        clean_video, st_video = clean_ocr_text(raw_video)
        ocr_text, cross_dups = merge_ocr_channels(clean_gallery, clean_desc, clean_video)

        total_cross_dups += cross_dups
        total_raw_combined_chars += len(raw_combined)
        total_clean_combined_chars += len(ocr_text)

        for name, raw_val, clean_val, st in (
            ("gallery", raw_gallery, clean_gallery, st_gallery),
            ("description", raw_desc, clean_desc, st_desc),
            ("video", raw_video, clean_video, st_video),
        ):
            bucket = channel_totals[name]
            for key in ("raw_lines", "kept_lines", "removed_banner", "removed_short_noise", "removed_garbled", "removed_duplicate"):
                bucket[key] += st[key]
            bucket["raw_chars"] += len(raw_val)
            bucket["clean_chars"] += len(clean_val)

        local_media = _normalize_local_media_paths(post.get("media_path"))
        primary_media = local_media[0] if local_media else None

        brand_obj = meta.get("brand")
        brand_name = brand_obj.get("name") if isinstance(brand_obj, dict) else (str(brand_obj) if brand_obj else None)
        seller = meta.get("seller") if isinstance(meta.get("seller"), dict) else {}
        cleaned_specs, specs_flat = _flatten_specifications(meta.get("specifications"))
        breadcrumbs = [
            b["name"]
            for b in (meta.get("breadcrumbs") or [])
            if isinstance(b, dict) and isinstance(b.get("name"), str) and b["name"].strip()
        ]

        text_key = re.sub(r"\s+", " ", post_text).strip().lower()
        dup_of = seen_texts.get(text_key)
        is_dup = dup_of is not None
        if not is_dup:
            seen_texts[text_key] = pid

        reg_hints = extract_regulatory_hints(post_text, ocr_text)
        if reg_hints["dksp_numbers"]:
            reg_counts["posts_with_dksp"] += 1
        if reg_hints["cbsp_numbers"]:
            reg_counts["posts_with_cbsp"] += 1
        if reg_hints["certifications"]:
            reg_counts["posts_with_certifications"] += 1

        domain = prov.get("domain") or ocr.get("domain")
        product_category = post.get("product_category")
        if domain:
            domain_counts[domain] += 1
        if product_category:
            category_counts[product_category] += 1

        source_post_id = pid.split(":", 1)[1] if ":" in pid else pid
        record = {
            "post_id": pid,
            "source_post_id": source_post_id,
            "platform": "tiki",
            "post_date": post.get("post_date"),
            "post_text": post_text,
            "ocr_text": ocr_text,
            "transcript_text": None,
            "media_path": primary_media,
            "post_url": post.get("post_url") or ocr.get("post_url"),
            "publisher_id": str(seller["id"]) if seller.get("id") is not None else None,
            "publisher_name": seller.get("name"),
            "publisher_url": seller.get("link"),
            "comments": post.get("comments"),
            "likes": post.get("likes"),
            "shares": post.get("shares"),
            "crawled_at": prov.get("collected_at"),
            "product_category": product_category,
            "domain": domain,
            "search_keyword": prov.get("keyword"),
            "claim_text": post.get("claim_text"),
            "claim_type": post.get("claim_type"),
            "claim_source": None,
            "evidence_url": post.get("evidence_url"),
            "evidence_excerpt": post.get("evidence_excerpt"),
            "evidence_type": None,
            "regulation_reference": None,
            "label": post.get("label"),
            "annotator": post.get("annotator"),
            "annotation_reason": post.get("annotation_reason"),
            "review_status": post.get("review_status") or "unreviewed",
            "ocr_channels": {
                "gallery_ocr_text": clean_gallery,
                "description_ocr_text": clean_desc,
                "video_ocr_text": clean_video,
            },
            "metadata": {
                "stable_id": ocr.get("stable_id"),
                "product_id": meta.get("product_id"),
                "spid": meta.get("spid"),
                "sku": meta.get("sku"),
                "title": title,
                "short_description": short_desc,
                "tiki_category_id": prov.get("tiki_category_id"),
                "source_mode": prov.get("source_mode"),
                "price": meta.get("price"),
                "original_price": meta.get("original_price"),
                "discount_rate": meta.get("discount_rate"),
                "rating_average": meta.get("rating_average"),
                "review_count": meta.get("review_count"),
                "favourite_count": meta.get("favourite_count"),
                "quantity_sold": meta.get("quantity_sold"),
                "brand_name": brand_name,
                "seller": seller or None,
                "breadcrumbs": breadcrumbs,
                "specs_flat": specs_flat,
                "specifications": cleaned_specs,
                "image_urls": meta.get("image_urls") or [],
                "video_urls": meta.get("video_urls") or [],
                "local_media_paths": local_media,
            },
            "regulatory_hints": reg_hints,
            "is_duplicate_text": is_dup,
            "duplicate_of": dup_of,
            "data_quality": {
                "ocr_stats_raw": ocr.get("quality_stats") or {},
                "ocr_decode_errors": error_counts.get(pid, 0),
                "video_frames": video_manifest_stats.get(pid, {"ok": 0, "non_ok": 0}),
                "cleaning": {
                    "gallery": st_gallery,
                    "description": st_desc,
                    "video": st_video,
                    "cross_channel_duplicates_removed": cross_dups,
                    "raw_combined_chars": len(raw_combined),
                    "clean_ocr_chars": len(ocr_text),
                },
            },
        }
        merged_rows.append(record)

        if len(samples) < 5 and len(raw_combined) > 300:
            samples.append({
                "post_id": pid,
                "title": title,
                "raw_chars": len(raw_combined),
                "clean_chars": len(ocr_text),
                "raw_excerpt": raw_combined[:500],
                "clean_excerpt": ocr_text[:500],
            })

    dedup_rows = [row for row in merged_rows if not row["is_duplicate_text"]]

    pii_post_counts: collections.Counter[str] = collections.Counter()
    pii_ocr_counts: collections.Counter[str] = collections.Counter()
    anon_rows: list[dict[str, Any]] = []
    for row in dedup_rows:
        anon_post, c_post = anonymize_text(row["post_text"])
        anon_ocr, c_ocr = anonymize_text(row["ocr_text"])
        anon_channels = {
            k: anonymize_text(v)[0]
            for k, v in row["ocr_channels"].items()
        }
        pii_post_counts.update(c_post)
        pii_ocr_counts.update(c_ocr)
        anon_rows.append({
            **row,
            "post_text": anon_post,
            "ocr_text": anon_ocr,
            "ocr_channels": anon_channels,
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    merged_out = out_dir / "tiki_cleaned_merged.jsonl"
    dedup_out = out_dir / "tiki_cleaned_dedup.jsonl"
    anon_out = out_dir / "tiki_cleaned_dedup_anon.jsonl"
    report_out = out_dir / "tiki_clean_report.json"

    for path, rows in ((merged_out, merged_rows), (dedup_out, dedup_rows), (anon_out, anon_rows)):
        payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        path.write_text(payload, encoding="utf-8")

    char_reduction_pct = (
        round((1 - total_clean_combined_chars / total_raw_combined_chars) * 100, 2)
        if total_raw_combined_chars
        else 0.0
    )
    report = {
        "input_counts": {
            "posts": len(posts_map),
            "events": len(events_map),
            "ocr_aggregated": len(ocr_map),
        },
        "output_counts": {
            "merged": len(merged_rows),
            "dedup": len(dedup_rows),
            "dedup_anon": len(anon_rows),
            "duplicates_flagged": len(merged_rows) - len(dedup_rows),
        },
        "domains": dict(domain_counts),
        "product_categories": dict(category_counts),
        "ocr_cleaning_summary": {
            "channels": channel_totals,
            "cross_channel_duplicates_removed": total_cross_dups,
            "raw_combined_chars": total_raw_combined_chars,
            "clean_ocr_chars": total_clean_combined_chars,
            "char_reduction_pct": char_reduction_pct,
            "empty_clean_ocr_posts": sum(1 for r in merged_rows if not r["ocr_text"].strip()),
        },
        "regulatory_hints_summary": dict(reg_counts),
        "pii_masked_in_dedup": {
            "post_text": dict(pii_post_counts),
            "ocr_text": dict(pii_ocr_counts),
        },
        "samples": samples,
    }
    report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--posts", type=Path, default=DEFAULT_POSTS)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--ocr-dir", type=Path, default=DEFAULT_OCR_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    report = clean_and_merge(
        posts_path=args.posts,
        events_path=args.events,
        ocr_dir=args.ocr_dir,
        out_dir=args.out_dir,
    )
    print(json.dumps(report["output_counts"], ensure_ascii=False))
    print(json.dumps(report["ocr_cleaning_summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
