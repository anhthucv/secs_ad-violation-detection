"""Audit, clean, and merge Facebook OCR dataset (`data_fb`) with crawler `posts.jsonl`.

Supports two modes:
  1. Posts-anchored mode (`--posts data/raw/posts.jsonl`):
     LEFT JOINs all crawler posts with cleaned `data_fb` OCR, applies scope filtering
     with OCR rescue for empty/short captions, deduplicates, anonymizes PII, and writes:
       - fb_cleaned_merged.jsonl
       - fb_cleaned_scoped_dedup.jsonl
       - fb_cleaned_scoped_dedup_anon.jsonl
       - fb_rejected.jsonl
       - fb_clean_report.json
  2. OCR-only mode (no `--posts`):
     Cleans and deduplicates `data_fb/ocr_aggregated.jsonl` standalone.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from clean_tiki_data import (  # noqa: E402
    _PROTECTED_RE,
    _SHORT_NOISE_WHITELIST,
    _dedup_key,
    _is_garbled_word,
    anonymize_text,
    extract_regulatory_hints,
    merge_ocr_channels,
    normalize_text_field,
)

REPO_ROOT = SCRIPTS_DIR.parents[1]
DEFAULT_OCR_DIR = REPO_ROOT / "data" / "data_fb"
DEFAULT_OUT_DIR = DEFAULT_OCR_DIR / "cleaned"

_FB_UI_RE = re.compile(
    r"^(?:"
    r"sponsored|được\s*tài\s*trợ|xem\s*thêm|tìm\s*hiểu\s*thêm|"
    r"gửi\s*tin\s*nhắn|nhắn\s*tin\s*ngay|đặt\s*hàng\s*ngay|mua\s*ngay|đăng\s*ký\s*ngay|"
    r"capcut|tiktok|clideo\.com|like\s*&\s*share|follow"
    r")\W*$",
    re.IGNORECASE,
)

_GARBLED_ASCII_TAIL_RE = re.compile(r"(?:cp|gp|yp|fp|kp|vp|wp|zp|bp|dp|tp)$", re.IGNORECASE)
_TRIPLE_TAIL_CONSONANT_RE = re.compile(r"[bcdfghjklmnpqrstvwxz]{3,}$", re.IGNORECASE)
_INIT_DOUBLE_CONSONANT_RE = re.compile(r"^([bcdfghjklmnpqrstvwxz])\1", re.IGNORECASE)

# Scope filtering & category refinement (aligned with crawler/crawl_posts.py & dataset/scripts/2_filter_scope.py).
CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "giam_can": ["giảm cân", "giảm mỡ", "tiêu mỡ", "eo thon", "detox"],
    "tang_can_chieu_cao": ["tăng cân", "tăng chiều cao", "biếng ăn"],
    "xuong_khop": ["xương khớp", "thoái hóa", "thoát vị", "glucosamine", "canxi", "đau lưng"],
    "sinh_ly": ["sinh lý", "sinh lực", "bổ thận", "tráng dương", "testosterone"],
    "tieu_hoa": ["dạ dày", "đại tràng", "tiêu hóa", "men vi sinh", "táo bón", "trào ngược"],
    "tim_mach_tieu_duong": ["tiểu đường", "đường huyết", "huyết áp", "mỡ máu", "cholesterol", "tim mạch"],
    "lam_dep": ["trắng da", "collagen", "nám", "glutathione", "rụng tóc", "nội tiết"],
    "gan": ["giải độc gan", "men gan", "mát gan", "bổ gan"],
    "than_kinh_giac_ngu": ["mất ngủ", "giấc ngủ", "trí nhớ", "bổ não", "tuần hoàn não", "đau đầu"],
    "mien_dich": ["miễn dịch", "đề kháng", "vitamin", "ung thư", "đông trùng"],
}
EXTRA_SCOPE_KEYWORDS: dict[str, list[str]] = {
    "cham_soc_da": [
        "serum", "kem dưỡng", "kem chống nắng", "chống nắng", "sữa rửa mặt", "mặt nạ", "tinh chất",
        "trị mụn", "mụn", "thâm", "sạm", "peel", "tái tạo da", "dưỡng da", "dưỡng trắng", "tắm trắng",
        "retinol", "niacinamide", "vitamin c", "dầu gội", "mọc tóc", "dược mỹ phẩm", "mỹ phẩm",
    ],
    "thuc_pham_chuc_nang": [
        "thực phẩm chức năng", "tpcn", "tpbvsk", "thực phẩm bảo vệ sức khỏe", "viên uống",
        "nmn", "omega", "d3k2", "probiotic", "men vi sinh", "thảo dược", "đông y", "yến sào",
        "nhân sâm", "hồng sâm", "cao hồng", "trà thảo mộc", "bổ sung", "dinh dưỡng", "kha tử",
    ],
    "sua_dinh_duong": ["sữa bột", "sữa công thức", "sữa non", "sữa dinh dưỡng", "sữa tăng cân", "whey"],
    "thuoc": ["thuốc", "điều trị", "chữa", "trị bệnh", "kháng sinh", "đặc trị"],
    "suc_khoe_chung": [
        "sức khỏe", "sức khoẻ", "hỗ trợ", "công bố", "kiểm nghiệm", "dược", "bệnh", "tiểu đêm", "tiểu bọt",
        "thận", "u xơ", "u nang", "u tuyến", "tưa lưỡi", "viêm", "sẹo", "tàn nhang", "nám", "tăng đề kháng",
        "hoạt chất", "chiết xuất", "bác sĩ", "bs tư vấn", "phục hồi", "khớp", "răng miệng", "hôi miệng",
        "viên đặt", "se khít", "bộ y tế", "cấp phép", "kẽm", "whey", "b12", "chăm sóc da", "skincare", "skin",
        "da sáng", "nụ vối", "uống", "giảm cân", "đào thải", "bổ", "tâm sinh lý",
    ],
    "thiet_bi_y_te": ["máy đo huyết áp", "máy massage", "đai lưng", "nẹp", "máy xông", "khẩu trang y tế", "máy đo đường huyết"],
}

_CATEGORY_RE = {
    cat: re.compile(r"\b(?:" + "|".join(map(re.escape, kws)) + r")\b")
    for cat, kws in CATEGORY_KEYWORDS.items()
}
_EXTRA_RE = {
    cat: re.compile(r"\b(?:" + "|".join(map(re.escape, kws)) + r")\b")
    for cat, kws in EXTRA_SCOPE_KEYWORDS.items()
}
_IN_SCOPE_RE = re.compile(
    r"\b(?:"
    + "|".join(map(re.escape, [k for kws in (*CATEGORY_KEYWORDS.values(), *EXTRA_SCOPE_KEYWORDS.values()) for k in kws]))
    + r")\b"
)
_CJK_RE = re.compile(r"[㐀-鿿]")
_MIN_SCOPE_LEN = 30


def normalize_fb_post_id(raw_id: str) -> tuple[str, str, str]:
    """Normalize `FacebookAds_<id>` / `Facebook_<id>` into `(post_id, platform, source_post_id)`."""
    raw = (raw_id or "").strip()
    if ":" in raw:
        platform, source_id = raw.split(":", 1)
        platform_low = platform.strip().lower()
        return f"{platform_low}:{source_id.strip()}", platform_low, source_id.strip()
    if "_" in raw:
        prefix, source_id = raw.split("_", 1)
        platform_low = prefix.strip().lower()
        return f"{platform_low}:{source_id.strip()}", platform_low, source_id.strip()
    return raw, "unknown", raw


def _scope_normalize(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"(?<=[^\W\d])\.(?=[^\W\d])", "", folded)


def _is_cjk_dominated(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and (len(_CJK_RE.findall(text)) / len(letters) > 0.2)


def _infer_category(text: str, current_category: str | None) -> str:
    if current_category and current_category != "khac":
        return current_category
    norm = _scope_normalize(text)
    hits = {cat: len(rx.findall(norm)) for cat, rx in _CATEGORY_RE.items()}
    best = max(hits, key=hits.get)
    if hits[best]:
        return best
    for cat, rx in _EXTRA_RE.items():
        if rx.search(norm):
            return cat
    return current_category or "khac"


def evaluate_post_scope(post_text: str, ocr_text: str, media_path: str | None) -> tuple[str, str | None]:
    """Evaluate in-scope status using 2_filter_scope rules plus OCR rescue for empty/short captions.

    Returns `(scope_status, reject_reason)` where `scope_status` is one of:
    `"in_scope"`, `"rescued_by_ocr"`, or `"rejected"`.
    """
    text = (post_text or "").strip()
    if not text:
        reason = "rong_can_ocr" if media_path else "rong_khong_media"
    elif "{{" in text:
        return "rejected", "mau_quang_cao_hong"
    elif _is_cjk_dominated(text):
        return "rejected", "tieng_trung"
    elif len(text) < _MIN_SCOPE_LEN:
        reason = "qua_ngan"
    elif not _IN_SCOPE_RE.search(_scope_normalize(text)):
        return "rejected", "ngoai_tu_vung_pham_vi"
    else:
        return "in_scope", None

    ocr_clean = (ocr_text or "").strip()
    if (
        reason in {"rong_can_ocr", "qua_ngan"}
        and len(ocr_clean) >= _MIN_SCOPE_LEN
        and not _is_cjk_dominated(ocr_clean)
        and _IN_SCOPE_RE.search(_scope_normalize(ocr_clean))
    ):
        return "rescued_by_ocr", None
    return "rejected", reason


def _is_fb_garbled_token(word: str) -> bool:
    if _is_garbled_word(word):
        return True
    alpha = re.sub(r"[^A-Za-zÀ-ỹ]", "", word)
    if not alpha:
        return False
    if alpha.isascii():
        if len(alpha) >= 4 and _INIT_DOUBLE_CONSONANT_RE.search(alpha) and alpha.lower() != "llama":
            return True
        if len(alpha) >= 4 and _GARBLED_ASCII_TAIL_RE.search(alpha):
            return True
        if len(alpha) >= 4 and _TRIPLE_TAIL_CONSONANT_RE.search(alpha) and alpha.lower() not in {"html", "http", "https"}:
            return True
        if len(alpha) >= 2 and alpha[0].islower() and any(ch.isupper() for ch in alpha[1:]) and alpha not in {"pH", "mL", "dB"}:
            return True
    return False


def clean_fb_ocr_text(raw_text: str) -> tuple[str, dict[str, int]]:
    """Clean one Facebook/video OCR channel line-by-line while protecting medical/claim text."""
    stats = {
        "raw_lines": 0,
        "kept_lines": 0,
        "removed_ui": 0,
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

        if _FB_UI_RE.match(line):
            stats["removed_ui"] += 1
            continue

        protected = bool(_PROTECTED_RE.search(line))
        if not protected:
            alnum_only = re.sub(r"[^0-9A-Za-zÀ-ỹ]", "", line)
            if (len(line) <= 2 or len(alnum_only) <= 2) and alnum_only.lower() not in _SHORT_NOISE_WHITELIST:
                stats["removed_short_noise"] += 1
                continue
            if alnum_only.isdigit() and len(alnum_only) <= 2:
                stats["removed_short_noise"] += 1
                continue

            alnum_ratio = sum(c.isalnum() for c in line) / len(line)
            if len(line) >= 4 and alnum_ratio < 0.45:
                stats["removed_garbled"] += 1
                continue

            words = line.split()
            if words:
                core_garbled = sum(1 for w in words if _is_garbled_word(w))
                fb_garbled = sum(1 for w in words if _is_fb_garbled_token(w))
                if len(line) >= 5 and core_garbled / len(words) >= 0.5:
                    stats["removed_garbled"] += 1
                    continue
                if len(words) >= 2 and fb_garbled / len(words) >= 0.5:
                    stats["removed_garbled"] += 1
                    continue
                if len(words) == 1 and len(line) >= 4 and fb_garbled == 1 and line.isascii():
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


def _normalize_media_path_value(value: Any) -> str | None:
    if isinstance(value, str):
        cleaned = value.strip().replace("\\", "/")
        if cleaned and cleaned != "None" and not cleaned.lower().startswith(("http://", "https://")):
            return cleaned
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, str):
                cleaned = item.strip().replace("\\", "/")
                if cleaned and cleaned != "None" and not cleaned.lower().startswith(("http://", "https://")):
                    return cleaned
    return None


def _load_posts_list(posts_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with posts_path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            obj = json.loads(line)
            row = obj["post"] if isinstance(obj.get("post"), dict) else obj
            rows.append(row)
    return rows


def _load_video_manifest(
    manifest_path: Path | None,
    *,
    check_frames_disk: bool = False,
    frames_dir: Path | None = None,
) -> tuple[dict[str, dict[str, int]], dict[str, int]]:
    per_post: dict[str, dict[str, int]] = {}
    summary = {
        "manifest_rows": 0,
        "status_ok": 0,
        "status_non_ok": 0,
        "checked_disk": 0,
        "missing_on_disk": 0,
        "zero_byte_on_disk": 0,
    }
    if manifest_path is None or not manifest_path.is_file():
        return per_post, summary
    with manifest_path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            obj = json.loads(line)
            summary["manifest_rows"] += 1
            norm_id, _, _ = normalize_fb_post_id(str(obj.get("post_id", "")))
            bucket = per_post.setdefault(norm_id, {"ok": 0, "non_ok": 0})
            if obj.get("status") == "ok":
                bucket["ok"] += 1
                summary["status_ok"] += 1
            else:
                bucket["non_ok"] += 1
                summary["status_non_ok"] += 1
            if check_frames_disk and frames_dir is not None and obj.get("frame_rel_path"):
                summary["checked_disk"] += 1
                fp = frames_dir / obj["frame_rel_path"]
                if not fp.is_file():
                    summary["missing_on_disk"] += 1
                elif fp.stat().st_size == 0:
                    summary["zero_byte_on_disk"] += 1
    return per_post, summary


def _empty_channel_totals() -> dict[str, dict[str, int]]:
    return {
        ch: {
            "raw_lines": 0,
            "kept_lines": 0,
            "removed_ui": 0,
            "removed_short_noise": 0,
            "removed_garbled": 0,
            "removed_duplicate": 0,
            "raw_chars": 0,
            "clean_chars": 0,
        }
        for ch in ("gallery", "description", "video")
    }


def _clean_ocr_entry(
    ocr: dict[str, Any],
    channel_totals: dict[str, dict[str, int]],
) -> dict[str, Any]:
    raw_gallery = ocr.get("gallery_ocr_text") or ""
    raw_desc = ocr.get("description_ocr_text") or ""
    raw_video = ocr.get("video_ocr_text") or ""
    raw_combined = ocr.get("combined_media_ocr_text") or ""

    clean_gallery, st_gallery = clean_fb_ocr_text(raw_gallery)
    clean_desc, st_desc = clean_fb_ocr_text(raw_desc)
    clean_video, st_video = clean_fb_ocr_text(raw_video)
    ocr_text, cross_dups = merge_ocr_channels(clean_gallery, clean_desc, clean_video)

    for name, raw_val, clean_val, st in (
        ("gallery", raw_gallery, clean_gallery, st_gallery),
        ("description", raw_desc, clean_desc, st_desc),
        ("video", raw_video, clean_video, st_video),
    ):
        bucket = channel_totals[name]
        for key in ("raw_lines", "kept_lines", "removed_ui", "removed_short_noise", "removed_garbled", "removed_duplicate"):
            bucket[key] += st[key]
        bucket["raw_chars"] += len(raw_val)
        bucket["clean_chars"] += len(clean_val)

    return {
        "raw_post_id": str(ocr["post_id"]),
        "domain": ocr.get("domain"),
        "ocr_text": ocr_text,
        "ocr_channels": {
            "gallery_ocr_text": clean_gallery,
            "description_ocr_text": clean_desc,
            "video_ocr_text": clean_video,
        },
        "quality_stats_raw": ocr.get("quality_stats") or {},
        "raw_combined": raw_combined,
        "cleaning_stats": {
            "gallery": st_gallery,
            "description": st_desc,
            "video": st_video,
            "cross_channel_duplicates_removed": cross_dups,
            "raw_combined_chars": len(raw_combined),
            "clean_ocr_chars": len(ocr_text),
        },
    }


def _anonymize_row(row: dict[str, Any], pii_post: collections.Counter[str], pii_ocr: collections.Counter[str]) -> dict[str, Any]:
    anon_ocr, c_ocr = anonymize_text(row["ocr_text"])
    anon_channels = {k: anonymize_text(v)[0] for k, v in row["ocr_channels"].items()}
    pii_ocr.update(c_ocr)
    anon_post = row["post_text"]
    if isinstance(anon_post, str) and anon_post:
        anon_post, c_post = anonymize_text(anon_post)
        pii_post.update(c_post)
    return {
        **row,
        "post_text": anon_post,
        "ocr_text": anon_ocr,
        "ocr_channels": anon_channels,
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(payload, encoding="utf-8")


def clean_fb_dataset(
    *,
    ocr_dir: Path,
    out_dir: Path,
    posts_path: Path | None = None,
    check_frames: bool = False,
) -> dict[str, Any]:
    manifest_per_post, manifest_summary = _load_video_manifest(
        ocr_dir / "video_frames_manifest.jsonl",
        check_frames_disk=check_frames,
        frames_dir=ocr_dir / "video_frames",
    )

    agg_path = ocr_dir / "ocr_aggregated.jsonl"
    raw_ocr_rows: list[dict[str, Any]] = []
    with agg_path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                raw_ocr_rows.append(json.loads(line))

    channel_totals = _empty_channel_totals()
    ocr_by_id: dict[str, dict[str, Any]] = {}
    for raw_ocr in raw_ocr_rows:
        norm_id, _, _ = normalize_fb_post_id(str(raw_ocr["post_id"]))
        ocr_by_id[norm_id] = _clean_ocr_entry(raw_ocr, channel_totals)

    total_cross_dups = sum(entry["cleaning_stats"]["cross_channel_duplicates_removed"] for entry in ocr_by_id.values())
    total_raw_combined_chars = sum(entry["cleaning_stats"]["raw_combined_chars"] for entry in ocr_by_id.values())
    total_clean_combined_chars = sum(entry["cleaning_stats"]["clean_ocr_chars"] for entry in ocr_by_id.values())
    char_reduction_pct = (
        round((1 - total_clean_combined_chars / total_raw_combined_chars) * 100, 2)
        if total_raw_combined_chars
        else 0.0
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    if posts_path is not None:
        return _run_posts_anchored_merge(
            posts_path=posts_path,
            ocr_by_id=ocr_by_id,
            manifest_per_post=manifest_per_post,
            manifest_summary=manifest_summary,
            channel_totals=channel_totals,
            total_cross_dups=total_cross_dups,
            total_raw_combined_chars=total_raw_combined_chars,
            total_clean_combined_chars=total_clean_combined_chars,
            char_reduction_pct=char_reduction_pct,
            out_dir=out_dir,
        )

    return _run_ocr_only_clean(
        ocr_by_id=ocr_by_id,
        manifest_per_post=manifest_per_post,
        manifest_summary=manifest_summary,
        channel_totals=channel_totals,
        total_cross_dups=total_cross_dups,
        total_raw_combined_chars=total_raw_combined_chars,
        total_clean_combined_chars=total_clean_combined_chars,
        char_reduction_pct=char_reduction_pct,
        out_dir=out_dir,
    )


def _run_posts_anchored_merge(
    *,
    posts_path: Path,
    ocr_by_id: dict[str, dict[str, Any]],
    manifest_per_post: dict[str, dict[str, int]],
    manifest_summary: dict[str, int],
    channel_totals: dict[str, dict[str, int]],
    total_cross_dups: int,
    total_raw_combined_chars: int,
    total_clean_combined_chars: int,
    char_reduction_pct: float,
    out_dir: Path,
) -> dict[str, Any]:
    posts_list = _load_posts_list(posts_path)
    merged_rows: list[dict[str, Any]] = []
    scoped_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []

    platform_counts: collections.Counter[str] = collections.Counter()
    scope_counts: collections.Counter[str] = collections.Counter()
    reject_counts: collections.Counter[str] = collections.Counter()
    category_counts: collections.Counter[str] = collections.Counter()
    reg_counts: collections.Counter[str] = collections.Counter()

    seen_dedup: dict[str, str] = {}
    matched_ocr_ids: set[str] = set()
    samples: list[dict[str, Any]] = []

    for post in posts_list:
        post_id, norm_platform, source_post_id = normalize_fb_post_id(str(post.get("post_id", "")))
        platform = post.get("platform") or norm_platform
        platform_counts[platform] += 1

        ocr_entry = ocr_by_id.get(post_id)
        if ocr_entry is not None:
            matched_ocr_ids.add(post_id)
        ocr_text = ocr_entry["ocr_text"] if ocr_entry else ""
        ocr_channels = ocr_entry["ocr_channels"] if ocr_entry else {
            "gallery_ocr_text": "",
            "description_ocr_text": "",
            "video_ocr_text": "",
        }
        post_text = normalize_text_field(post.get("post_text") or "")
        media_path = _normalize_media_path_value(post.get("media_path"))

        scope_status, reject_reason = evaluate_post_scope(post_text, ocr_text, media_path)
        scope_counts[scope_status] += 1
        if reject_reason is not None:
            reject_counts[reject_reason] += 1

        inferred_cat = post.get("product_category")
        if scope_status != "rejected":
            basis = ocr_text if scope_status == "rescued_by_ocr" else post_text
            inferred_cat = _infer_category(basis, inferred_cat)
            category_counts[inferred_cat] += 1

        is_dup = False
        dup_of: str | None = None
        if scope_status != "rejected":
            dedup_basis = post_text.strip() if post_text.strip() else ocr_text.strip()
            dedup_key = re.sub(r"\s+", " ", dedup_basis).strip().lower()
            if dedup_key in seen_dedup:
                is_dup = True
                dup_of = seen_dedup[dedup_key]
            else:
                seen_dedup[dedup_key] = post_id

        reg_hints = extract_regulatory_hints(post_text, ocr_text)
        if reg_hints["dksp_numbers"]:
            reg_counts["posts_with_dksp"] += 1
        if reg_hints["cbsp_numbers"]:
            reg_counts["posts_with_cbsp"] += 1
        if reg_hints["certifications"]:
            reg_counts["posts_with_certifications"] += 1

        record = {
            "post_id": post_id,
            "raw_post_id": ocr_entry["raw_post_id"] if ocr_entry else str(post.get("post_id", "")),
            "source_post_id": source_post_id,
            "platform": platform,
            "post_date": post.get("post_date"),
            "post_text": post_text,
            "ocr_text": ocr_text,
            "transcript_text": None,
            "media_path": media_path,
            "post_url": post.get("post_url"),
            "comments": post.get("comments"),
            "likes": post.get("likes"),
            "shares": post.get("shares"),
            "product_category": inferred_cat,
            "domain": ocr_entry["domain"] if ocr_entry else None,
            "search_keyword": post.get("search_keyword"),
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
            "ocr_channels": ocr_channels,
            "regulatory_hints": reg_hints,
            "scope_status": scope_status,
            "reject_reason": reject_reason,
            "is_duplicate": is_dup,
            "duplicate_of": dup_of,
            "data_quality": {
                "has_merged_post_metadata": True,
                "has_ocr": ocr_entry is not None,
                "ocr_stats_raw": ocr_entry["quality_stats_raw"] if ocr_entry else {},
                "video_frames": manifest_per_post.get(post_id, {"ok": 0, "non_ok": 0}),
                "cleaning": ocr_entry["cleaning_stats"] if ocr_entry else None,
            },
        }
        merged_rows.append(record)
        if scope_status == "rejected":
            rejected_rows.append(record)
        elif not is_dup:
            scoped_rows.append(record)

        if ocr_entry and len(samples) < 5 and len(ocr_entry["raw_combined"]) > 200:
            samples.append({
                "post_id": post_id,
                "raw_post_id": ocr_entry["raw_post_id"],
                "scope_status": scope_status,
                "raw_chars": len(ocr_entry["raw_combined"]),
                "clean_chars": len(ocr_text),
                "raw_excerpt": ocr_entry["raw_combined"][:500],
                "clean_excerpt": ocr_text[:500],
            })

    pii_post: collections.Counter[str] = collections.Counter()
    pii_ocr: collections.Counter[str] = collections.Counter()
    anon_rows = [_anonymize_row(row, pii_post, pii_ocr) for row in scoped_rows]

    orphan_ocr_ids = sorted(set(ocr_by_id) - matched_ocr_ids)
    text_only_posts = sum(1 for r in merged_rows if not r["media_path"])

    _write_jsonl(out_dir / "fb_cleaned_merged.jsonl", merged_rows)
    _write_jsonl(out_dir / "fb_cleaned_scoped_dedup.jsonl", scoped_rows)
    _write_jsonl(out_dir / "fb_cleaned_scoped_dedup_anon.jsonl", anon_rows)
    _write_jsonl(out_dir / "fb_rejected.jsonl", rejected_rows)

    report = {
        "mode": "posts_anchored_merge",
        "input_counts": {
            "posts_total": len(posts_list),
            "posts_file": str(posts_path),
            "ocr_aggregated_total": len(ocr_by_id),
            "posts_matched_ocr": len(matched_ocr_ids),
            "posts_without_media_text_only": text_only_posts,
            "orphan_ocr_count": len(orphan_ocr_ids),
            "orphan_ocr_sample_ids": orphan_ocr_ids[:20],
        },
        "output_counts": {
            "merged_all": len(merged_rows),
            "in_scope_total": len(merged_rows) - len(rejected_rows),
            "scoped_dedup": len(scoped_rows),
            "scoped_dedup_anon": len(anon_rows),
            "duplicates_removed_in_scope": (len(merged_rows) - len(rejected_rows)) - len(scoped_rows),
            "rejected": len(rejected_rows),
        },
        "platforms": dict(platform_counts),
        "scope_summary": {
            "statuses": dict(scope_counts),
            "reject_reasons": dict(reject_counts),
            "categories_in_scope": dict(category_counts),
        },
        "video_frames_manifest_summary": manifest_summary,
        "ocr_cleaning_summary": {
            "channels": channel_totals,
            "cross_channel_duplicates_removed": total_cross_dups,
            "raw_combined_chars": total_raw_combined_chars,
            "clean_ocr_chars": total_clean_combined_chars,
            "char_reduction_pct": char_reduction_pct,
        },
        "regulatory_hints_summary": dict(reg_counts),
        "pii_masked_in_scoped_dedup": {
            "post_text": dict(pii_post),
            "ocr_text": dict(pii_ocr),
        },
        "samples": samples,
    }
    (out_dir / "fb_clean_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _run_ocr_only_clean(
    *,
    ocr_by_id: dict[str, dict[str, Any]],
    manifest_per_post: dict[str, dict[str, int]],
    manifest_summary: dict[str, int],
    channel_totals: dict[str, dict[str, int]],
    total_cross_dups: int,
    total_raw_combined_chars: int,
    total_clean_combined_chars: int,
    char_reduction_pct: float,
    out_dir: Path,
) -> dict[str, Any]:
    cleaned_rows: list[dict[str, Any]] = []
    seen_ocr_keys: dict[str, str] = {}
    platform_counts: collections.Counter[str] = collections.Counter()
    reg_counts: collections.Counter[str] = collections.Counter()
    samples: list[dict[str, Any]] = []

    for post_id, entry in ocr_by_id.items():
        _, platform, source_post_id = normalize_fb_post_id(entry["raw_post_id"])
        platform_counts[platform] += 1
        ocr_text = entry["ocr_text"]
        is_empty_ocr = not ocr_text.strip()
        dup_of: str | None = None
        is_dup_ocr = False
        if not is_empty_ocr:
            ocr_key = _dedup_key(ocr_text)
            dup_of = seen_ocr_keys.get(ocr_key)
            if dup_of is not None:
                is_dup_ocr = True
            else:
                seen_ocr_keys[ocr_key] = post_id

        reg_hints = extract_regulatory_hints("", ocr_text)
        if reg_hints["dksp_numbers"]:
            reg_counts["posts_with_dksp"] += 1
        if reg_hints["cbsp_numbers"]:
            reg_counts["posts_with_cbsp"] += 1
        if reg_hints["certifications"]:
            reg_counts["posts_with_certifications"] += 1

        record = {
            "post_id": post_id,
            "raw_post_id": entry["raw_post_id"],
            "source_post_id": source_post_id,
            "platform": platform,
            "post_date": None,
            "post_text": None,
            "ocr_text": ocr_text,
            "transcript_text": None,
            "media_path": None,
            "post_url": None,
            "comments": None,
            "likes": None,
            "shares": None,
            "product_category": None,
            "domain": entry["domain"],
            "search_keyword": None,
            "claim_text": None,
            "claim_type": None,
            "claim_source": None,
            "evidence_url": None,
            "evidence_excerpt": None,
            "evidence_type": None,
            "regulation_reference": None,
            "label": None,
            "annotator": None,
            "annotation_reason": None,
            "review_status": "unreviewed",
            "ocr_channels": entry["ocr_channels"],
            "regulatory_hints": reg_hints,
            "is_empty_ocr": is_empty_ocr,
            "is_duplicate_ocr": is_dup_ocr,
            "duplicate_of": dup_of,
            "data_quality": {
                "ocr_stats_raw": entry["quality_stats_raw"],
                "video_frames": manifest_per_post.get(post_id, {"ok": 0, "non_ok": 0}),
                "has_merged_post_metadata": False,
                "cleaning": entry["cleaning_stats"],
            },
        }
        cleaned_rows.append(record)
        if len(samples) < 5 and len(entry["raw_combined"]) > 200:
            samples.append({
                "post_id": post_id,
                "raw_post_id": entry["raw_post_id"],
                "raw_chars": len(entry["raw_combined"]),
                "clean_chars": len(ocr_text),
                "raw_excerpt": entry["raw_combined"][:500],
                "clean_excerpt": ocr_text[:500],
            })

    dedup_rows = [r for r in cleaned_rows if not r["is_empty_ocr"] and not r["is_duplicate_ocr"]]
    pii_post: collections.Counter[str] = collections.Counter()
    pii_ocr: collections.Counter[str] = collections.Counter()
    anon_rows = [_anonymize_row(row, pii_post, pii_ocr) for row in dedup_rows]

    _write_jsonl(out_dir / "fb_ocr_cleaned.jsonl", cleaned_rows)
    _write_jsonl(out_dir / "fb_ocr_cleaned_dedup.jsonl", dedup_rows)
    _write_jsonl(out_dir / "fb_ocr_cleaned_dedup_anon.jsonl", anon_rows)

    report = {
        "mode": "ocr_only",
        "input_counts": {
            "ocr_aggregated": len(cleaned_rows),
            "posts_file_provided": None,
            "posts_matched": 0,
        },
        "output_counts": {
            "cleaned_all": len(cleaned_rows),
            "dedup_non_empty": len(dedup_rows),
            "dedup_anon": len(anon_rows),
            "empty_ocr_rows": sum(1 for r in cleaned_rows if r["is_empty_ocr"]),
            "duplicate_ocr_rows": sum(1 for r in cleaned_rows if r["is_duplicate_ocr"]),
        },
        "platforms": dict(platform_counts),
        "video_frames_manifest_summary": manifest_summary,
        "ocr_cleaning_summary": {
            "channels": channel_totals,
            "cross_channel_duplicates_removed": total_cross_dups,
            "raw_combined_chars": total_raw_combined_chars,
            "clean_ocr_chars": total_clean_combined_chars,
            "char_reduction_pct": char_reduction_pct,
        },
        "regulatory_hints_summary": dict(reg_counts),
        "pii_masked_in_dedup": {
            "post_text": dict(pii_post),
            "ocr_text": dict(pii_ocr),
        },
        "samples": samples,
    }
    (out_dir / "fb_clean_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ocr-dir", type=Path, default=DEFAULT_OCR_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--posts", type=Path, help="Facebook crawler posts.jsonl to merge post_text and metadata")
    parser.add_argument("--check-frames", action="store_true", help="Check video_frames/*.jpg on disk for missing/0-byte files")
    args = parser.parse_args(argv)

    report = clean_fb_dataset(
        ocr_dir=args.ocr_dir,
        out_dir=args.out_dir,
        posts_path=args.posts,
        check_frames=args.check_frames,
    )
    print(json.dumps(report["output_counts"], ensure_ascii=False))
    if "scope_summary" in report:
        print(json.dumps(report["scope_summary"]["statuses"], ensure_ascii=False))
    print(json.dumps(report["ocr_cleaning_summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
