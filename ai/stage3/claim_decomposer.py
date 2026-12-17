"""Atomic Claim Decomposition (`C1..Cn`) for Stage 3 (T14) and Pilot Annotation (T10).

Supports two backends sharing the exact same output schema:
- `vllm`: Calls local GPU vLLM OpenAI-compatible `/v1/chat/completions` (`Qwen/Qwen2.5-7B-Instruct-AWQ`)
  with JSON Schema structured output enforcement.
- `rule`: Zero-dependency deterministic Vietnamese claim extractor for offline environments
  and unit/smoke runs.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from streaming.dictionary import file_payload, parse_snapshot  # noqa: E402
from streaming.normalization import normalize  # noqa: E402
from streaming.phrases import match_phrases  # noqa: E402

LOG = logging.getLogger(__name__)

CLAIM_TYPES: tuple[str, ...] = (
    "medical_treatment",
    "efficacy_exaggeration",
    "authority_certification",
    "ingredient_origin",
    "compliance_disclaimer",
    "general_health_claim",
)

CLAIM_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["claims"],
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["claim_text", "claim_source", "claim_type", "source_quote"],
                "properties": {
                    "claim_text": {"type": "string", "minLength": 10},
                    "claim_source": {"type": "string", "enum": ["post_text", "ocr_text", "asr_text"]},
                    "claim_type": {"type": "string", "enum": list(CLAIM_TYPES)},
                    "source_quote": {"type": "string", "minLength": 5},
                },
            },
        }
    },
}

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HASHTAG_RE = re.compile(r"#\S+")
_PHONE_RE = re.compile(r"(?:\+84|0)(?:[\s.\-]*\d){8,10}")
_EMOJI_SYMBOL_RE = re.compile(
    r"[\U00010000-\U0010FFFF\u2300-\u23FF\u25A0-\u25FF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D✦]+"
)
_CLAUSE_SPLIT_RE = re.compile(
    r"\n+|(?<=[.!?;])\s+|[•\U00010000-\U0010FFFF\u2300-\u23FF\u25A0-\u25FF\u2600-\u27BF\u2B00-\u2BFF✦]+"
)

_ADDRESS_ONLY_RE = re.compile(
    r"\b(?:phường|quận|huyện|tỉnh|thành\s+phố|phố|ngõ|hẻm|địa\s+chỉ|chi\s+nhánh|"
    r"showroom|cửa\s+sau|tòa\s+nhà|lô\s+\d+|tầng\s+\d+|pk\s+nam\s+khoa)\b",
    re.IGNORECASE,
)

_VALID_NUM_SUFFIXES = frozenset({
    "mg", "mcg", "ug", "iu", "ml", "g", "kg", "l", "h", "p", "s", "k",
    "tr", "ty", "tỷ", "m", "cm", "mm", "nm", "kcal", "cal", "v", "w",
    "mah", "hz", "dpi", "gb", "mb", "x", "d", "đ", "ng", "ngày", "tháng",
    "năm", "tuần", "giờ", "phút", "lần", "viên", "gói", "hộp", "chai", "lọ",
    "ống", "tuýp", "túi", "cái", "chiếc", "bộ", "tờ", "cốc", "ly", "muỗng",
    "thìa", "giọt", "tỷ", "triệu", "ngàn", "nghìn", "trăm", "chục", "tuổi",
})

_NOISE_BOILERPLATE_RE = re.compile(
    r"\b(?:freeship|miễn\s+phí\s+ship|đổi\s+trả|hoàn\s+trả|khuyến\s+mãi|"
    r"inbox|nhắn\s+tin|comment|liên\s+hệ\s+(?:ngay|hotline)|hotline|zalo|"
    r"tuyển\s+sỉ|cộng\s+tác\s+viên|địa\s+chỉ|aeon|điện\s+máy\s+xanh|emart|co\.op\s*mart|"
    r"giá\s+bán|giá\s+chỉ|ưu\s+đãi\s+hôm\s+nay|flash\s+sale|voucher|giỏ\s+hàng)\b",
    re.IGNORECASE,
)

_DISCLAIMER_RE = re.compile(
    r"\b(?:không\s+phải\s+là\s+thuốc|không\s+có\s+tác\s+dụng\s+thay\s+thế\s+thuốc\s+chữa\s+bệnh|"
    r"đọc\s+kỹ\s+hướng\s+dẫn\s+sử\s+dụng|tham\s+khảo\s+ý\s+kiến\s+bác\s+sĩ)\b",
    re.IGNORECASE,
)
_MEDICAL_TREATMENT_RE = re.compile(
    r"\b(?:chữa\s+khỏi|khỏi\s+hẳn|đặc\s+trị|dứt\s+điểm|trị\s+(?:dứt|khỏi|bệnh|mụn|nám|viêm|đau|ho|nấm)|"
    r"điều\s+trị|phòng\s+ngừa|ngăn\s+ngừa|ung\s+thư|tiểu\s+đường|huyết\s+áp|đột\s+quỵ|"
    r"tai\s+biến|xương\s+khớp|thoái\s+hóa|dạ\s+dày|đại\s+tràng|gan\s+nhiễm\s+mỡ|"
    r"suy\s+giảm|vô\s+sinh|yếu\s+sinh\s+lý|kháng\s+viêm|tiêu\s+u)\b",
    re.IGNORECASE,
)
_EXAGGERATION_RE = re.compile(
    r"\b(?:100%|tuyệt\s+đối|cam\s+kết\s+(?:hiệu\s+quả|hoàn\s+tiền)|hoàn\s+tiền\s+100%|"
    r"không\s+tác\s+dụng\s+phụ|số\s*1(?!\s+(?:phố|đường|hàng|ngõ|hẻm|tầng|lầu|quận|phường|xã|thôn|ấp|huyện|tỉnh|thành\s+phố|tp|hà\s+nội|hcm|đà\s+nẵng)\b)|"
    r"hàng\s+đầu|tốt\s+nhất|triệt\s+để|thần\s+kỳ|"
    r"sau\s+\d+\s+(?:ngày|tuần|giờ)|ngay\s+lần\s+đầu|vĩnh\s+viễn|mãi\s+mãi)\b",
    re.IGNORECASE,
)
_AUTHORITY_RE = re.compile(
    r"\b(?:bộ\s+y\s+tế|cục\s+(?:an\s+toàn\s+thực\s+phẩm|quản\s+lý\s+dược)|fda|gmp|who|"
    r"đksp|cbsp|số\s+công\s+bố|cấp\s+phép|bác\s+sĩ|dược\s+sĩ|chuyên\s+gia|"
    r"lương\s+y|viện\s+(?:da\s+liễu|dinh\s+dưỡng|y\s+học)|kiểm\s+nghiệm\s+lâm\s+sàng|chứng\s+nhận)\b",
    re.IGNORECASE,
)
_INGREDIENT_ORIGIN_RE = re.compile(
    r"\b(?:thành\s+phần|chiết\s+xuất|hàm\s+lượng|chứa|bổ\s+sung|xuất\s+xứ|nhập\s+khẩu|nội\s+địa|"
    r"vitamin|collagen|glucosamine|omega|curcumin|probiotic|lợi\s+khuẩn|canxi|kẽm|paracetamol)\b|\d+\s*(?:mg|mcg|iu|g|ml)\b",
    re.IGNORECASE,
)
_HEALTH_CLAIM_RE = re.compile(
    r"\b(?:hỗ\s+trợ|giúp|cải\s+thiện|tăng\s+cường|bảo\s+vệ|phục\s+hồi|làm\s+đẹp|dưỡng\s+trắng|"
    r"mờ\s+thâm|chống\s+lão\s+hóa|giảm\s+(?:cân|mỡ|đau|mụn|stress|mệt\s+mỏi)|tiêu\s+hóa|đề\s+kháng|giấc\s+ngủ)\b",
    re.IGNORECASE,
)


def _norm_tokens(text: str) -> set[str]:
    return set(re.findall(r"[0-9a-zA-Z\u00C0-\u1EFF]+", text.casefold()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _clean_clause(raw: str) -> str:
    text = unicodedata.normalize("NFKC", raw)
    text = _URL_RE.sub(" ", text)
    text = _HASHTAG_RE.sub(" ", text)
    text = _PHONE_RE.sub(" ", text)
    text = _EMOJI_SYMBOL_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^[\s\-•*+=>]+", "", text).strip()
    text = re.sub(r"^\d+[.)]\s+", "", text).strip()
    text = text.strip(" ,;:-")
    return text


def _is_garbled_ocr_clause(text: str) -> bool:
    """Detect OCR corruption (mixed digit-letter noise or broken case jumps) while allowing units & brands."""
    for tok in re.findall(r"[^\s,;()\[\]{}\"']+", text):
        clean = tok.strip(".:!?/-+*&")
        if len(clean) < 2:
            continue
        if any(c.isdigit() for c in clean):
            if re.match(
                r"^(?:d3k2|omega\d+|vitamin\w*|coq\d+|ph\d+|h\d+n\d+|b\d+|k\d+|mk\d+|ag\d+(?:-\d+)?|covid-?\d+)$",
                clean,
                re.IGNORECASE,
            ):
                continue
            if re.search(r"[a-zà-ỹ]\d+[a-zà-ỹ]", clean):
                return True
            m_mid = re.match(r"^([A-Za-zÀ-ỹ]+)\d+([A-Za-zÀ-ỹ]+)$", clean)
            if m_mid:
                left = m_mid.group(1)
                if not (left.isupper() and len(left) <= 3):
                    return True
            m_lead = re.match(r"^\d+([A-Za-zÀ-ỹ]+)$", clean)
            if m_lead:
                suffix = m_lead.group(1)
                if suffix.casefold() not in _VALID_NUM_SUFFIXES and not (suffix.isupper() and len(suffix) <= 3):
                    return True

        if re.search(
            r"[A-Z]{3,}[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
            clean,
        ):
            return True

        for run in re.findall(r"[^\W\d_]+", clean):
            if len(run) < 4:
                continue
            case_sig = "".join("U" if ch.isupper() else "L" if ch.islower() else "" for ch in run)
            if re.search(r"LU{2,}L|U{2,}L{2,}U", case_sig):
                return True
            if re.search(r"[a-z][A-Z][bcdfghjklmnpqrstvwxz]{2,}", run):
                return True
    return False


def _classify_claim(text: str, matched_phrase_ids: list[str]) -> str | None:
    if _DISCLAIMER_RE.search(text):
        return "compliance_disclaimer"
    if _MEDICAL_TREATMENT_RE.search(text):
        return "medical_treatment"
    if _EXAGGERATION_RE.search(text):
        return "efficacy_exaggeration"
    if _AUTHORITY_RE.search(text):
        return "authority_certification"
    for pid in matched_phrase_ids:
        if pid.startswith(("risk.", "evasion.")):
            return "efficacy_exaggeration"
        if pid.startswith(("authority.", "science.")):
            return "authority_certification"
    if _INGREDIENT_ORIGIN_RE.search(text):
        return "ingredient_origin"
    if _HEALTH_CLAIM_RE.search(text):
        return "general_health_claim"
    return None


def _score_claim(claim_type: str, matched_phrase_ids: list[str], source: str) -> tuple[int, int, int]:
    type_priority = {
        "medical_treatment": 6,
        "efficacy_exaggeration": 5,
        "authority_certification": 4,
        "compliance_disclaimer": 3,
        "ingredient_origin": 2,
        "general_health_claim": 1,
    }.get(claim_type, 0)
    source_priority = {"post_text": 3, "asr_text": 2, "ocr_text": 1}.get(source, 0)
    return (len(matched_phrase_ids) * 10 + type_priority, source_priority, -1)


def _extract_rule_claims(
    sources: list[tuple[str, str]],
    snapshot: Any,
    *,
    max_claims: int,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for source_name, raw_text in sources:
        if not raw_text:
            continue
        norm_text = normalize(raw_text, snapshot.replacements)
        for piece in _CLAUSE_SPLIT_RE.split(norm_text):
            cleaned = _clean_clause(piece)
            if not 18 <= len(cleaned) <= 240:
                continue
            words = cleaned.split()
            if len(words) < 4:
                continue
            alpha_chars = sum(1 for c in cleaned if c.isalpha())
            if alpha_chars < 10 or (alpha_chars / max(1, len(cleaned))) < 0.45:
                continue
            if _NOISE_BOILERPLATE_RE.search(cleaned) and not (_MEDICAL_TREATMENT_RE.search(cleaned) or _AUTHORITY_RE.search(cleaned)):
                continue
            if _ADDRESS_ONLY_RE.search(cleaned) and not (_MEDICAL_TREATMENT_RE.search(cleaned) or _HEALTH_CLAIM_RE.search(cleaned)):
                continue
            if source_name == "ocr_text" and _is_garbled_ocr_clause(cleaned):
                continue

            try:
                matches = match_phrases(cleaned, snapshot.phrases)
            except ValueError:
                matches = []
            phrase_ids = sorted({m["phrase_id"] for m in matches})
            claim_type = _classify_claim(cleaned, phrase_ids)
            if claim_type is None:
                continue

            score = _score_claim(claim_type, phrase_ids, source_name)
            candidates.append(
                {
                    "claim_text": cleaned,
                    "claim_source": source_name,
                    "claim_type": claim_type,
                    "source_quote": cleaned[:200],
                    "matched_phrase_ids": phrase_ids,
                    "_tokens": _norm_tokens(cleaned),
                    "_score": score,
                }
            )

    # Deduplicate near-identical claims across post_text and ocr_text, keeping highest priority
    candidates.sort(key=lambda item: (-item["_score"][0], -item["_score"][1], -len(item["claim_text"])))
    kept: list[dict[str, Any]] = []
    for cand in candidates:
        if any(_jaccard(cand["_tokens"], prev["_tokens"]) >= 0.70 for prev in kept):
            continue
        kept.append(cand)
        if len(kept) >= max_claims:
            break

    return [
        {
            "claim_id": f"C{idx}",
            "claim_text": item["claim_text"],
            "claim_source": item["claim_source"],
            "claim_type": item["claim_type"],
            "source_quote": item["source_quote"],
            "matched_phrase_ids": item["matched_phrase_ids"],
        }
        for idx, item in enumerate(kept, start=1)
    ]


def _parse_json_content(raw_content: str) -> dict[str, Any]:
    """Parse JSON from an OpenAI/vLLM message string, stripping optional Markdown code fences."""
    cleaned = raw_content.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            parsed = json.loads(cleaned[start : end + 1])
        else:
            raise
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object from vLLM, got {type(parsed).__name__}")
    return parsed


def check_vllm_health(
    base_url: str = "http://127.0.0.1:8000/v1",
    api_key: str = "EMPTY",
    *,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Check whether the OpenAI-compatible vLLM endpoint is reachable and serving models."""
    models_url = f"{base_url.rstrip('/')}/models"
    req = Request(
        models_url,
        headers={"Authorization": f"Bearer {api_key}"},
        method="GET",
    )
    with urlopen(req, timeout=timeout) as resp:  # noqa: S310
        body = json.loads(resp.read().decode("utf-8"))
    model_ids = [m.get("id") for m in body.get("data", []) if isinstance(m, dict) and m.get("id")]
    return {"ok": True, "url": models_url, "models": model_ids}


def _extract_vllm_claims(
    sources: list[tuple[str, str]],
    snapshot: Any,
    *,
    max_claims: int,
    base_url: str,
    model_name: str,
    api_key: str,
    timeout: float = 60.0,
) -> list[dict[str, Any]]:
    blocks = []
    for source_name, raw_text in sources:
        if raw_text.strip():
            norm = normalize(raw_text, snapshot.replacements)
            blocks.append(f"[{source_name.upper()}]\n{norm[:2500]}")
    if not blocks:
        return []

    system_prompt = (
        "Bạn là chuyên gia kiểm duyệt quảng cáo y tế Việt Nam. "
        "Hãy tách văn bản quảng cáo thành danh sách các tuyên bố nguyên tử (atomic claims) có thể kiểm chứng pháp lý/y khoa. "
        "Quy tắc: (1) Mỗi claim chỉ chứa 1 khẳng định độc lập về công dụng, điều trị, hiệu quả, chứng nhận, thành phần/xuất xứ hoặc khuyến cáo miễn trừ; "
        "(2) Bỏ qua giá bán, freeship, hotline, địa chỉ, lời chào, hashtag, và các thông báo tuyển dụng nhân sự (telesales, chạy quảng cáo, lương thưởng, phỏng vấn); "
        "(3) Không bịa thêm thông tin, source_quote phải trích nguyên văn từ đoạn nguồn tương ứng; "
        f"(4) Nếu bài không có tuyên bố nào về sản phẩm/y tế/sức khỏe thì trả về {{\"claims\": []}}; tối đa {max_claims} claim quan trọng nhất."
    )
    payload = {
        "model": model_name,
        "temperature": 0.0,
        "max_tokens": 1024,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "\n\n".join(blocks)},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "atomic_claims", "strict": True, "schema": CLAIM_JSON_SCHEMA},
        },
    }

    url = f"{base_url.rstrip('/')}/chat/completions"
    req = Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urlopen(req, timeout=timeout) as resp:  # noqa: S310
        body = json.loads(resp.read().decode("utf-8"))

    content = body["choices"][0]["message"]["content"]
    parsed = _parse_json_content(content)
    raw_claims = parsed.get("claims", [])

    deduped: list[dict[str, Any]] = []
    seen_toks: list[set[str]] = []
    for item in raw_claims:
        text = _clean_clause(str(item.get("claim_text") or ""))
        if len(text) < 10:
            continue
        toks = _norm_tokens(text)
        if any(_jaccard(toks, prev) >= 0.75 for prev in seen_toks):
            continue
        source = item.get("claim_source")
        if source not in ("post_text", "ocr_text", "asr_text"):
            source = "post_text"
        ctype = item.get("claim_type")
        if ctype not in CLAIM_TYPES:
            ctype = _classify_claim(text, []) or "general_health_claim"
        try:
            phrase_ids = sorted({m["phrase_id"] for m in match_phrases(text, snapshot.phrases)})
        except ValueError:
            phrase_ids = []
        deduped.append(
            {
                "claim_id": f"C{len(deduped) + 1}",
                "claim_text": text,
                "claim_source": source,
                "claim_type": ctype,
                "source_quote": str(item.get("source_quote") or text)[:200],
                "matched_phrase_ids": phrase_ids,
            }
        )
        seen_toks.append(toks)
        if len(deduped) >= max_claims:
            break
    return deduped


def decompose_claims(
    post_text: str | None,
    ocr_text: str | None = None,
    asr_text: str | None = None,
    *,
    snapshot: Any,
    backend: str = "rule",
    max_claims: int = 8,
    vllm_base_url: str = "http://127.0.0.1:8000/v1",
    vllm_model: str = "Qwen/Qwen2.5-7B-Instruct-AWQ",
    vllm_api_key: str = "EMPTY",
    timeout: float = 60.0,
) -> list[dict[str, Any]]:
    """Decompose `(post_text, ocr_text, asr_text)` into normalized atomic claims `C1..Cn`."""
    sources = [
        ("post_text", post_text or ""),
        ("ocr_text", ocr_text or ""),
        ("asr_text", asr_text or ""),
    ]
    if backend == "rule":
        return _extract_rule_claims(sources, snapshot, max_claims=max_claims)
    if backend == "vllm":
        return _extract_vllm_claims(
            sources,
            snapshot,
            max_claims=max_claims,
            base_url=vllm_base_url,
            model_name=vllm_model,
            api_key=vllm_api_key,
            timeout=timeout,
        )
    raise ValueError(f"Unsupported backend: {backend}")


def run_batch(
    *,
    input_jsonl: Path,
    out_jsonl: Path,
    out_csv: Path | None,
    dictionary_path: Path,
    backend: str = "rule",
    max_claims: int = 8,
    vllm_base_url: str = "http://127.0.0.1:8000/v1",
    vllm_model: str = "Qwen/Qwen2.5-7B-Instruct-AWQ",
    vllm_api_key: str = "EMPTY",
) -> dict[str, Any]:
    if not input_jsonl.is_file():
        raise FileNotFoundError(f"Input JSONL not found: {input_jsonl}")
    snapshot = parse_snapshot(file_payload(dictionary_path))
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if out_csv:
        out_csv.parent.mkdir(parents=True, exist_ok=True)

    stats: dict[str, Any] = {
        "backend": backend,
        "input_posts": 0,
        "posts_with_claims": 0,
        "total_claims": 0,
        "by_claim_type": {ctype: 0 for ctype in CLAIM_TYPES},
        "by_claim_source": {"post_text": 0, "ocr_text": 0, "asr_text": 0},
    }

    csv_rows: list[list[Any]] = []
    with input_jsonl.open("r", encoding="utf-8-sig") as fin, out_jsonl.open("w", encoding="utf-8") as fout:
        for idx, line in enumerate(fin, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            stats["input_posts"] += 1

            post_text = row.get("post_text") or ""
            ocr_text = row.get("ocr_text") or ""
            asr_text = row.get("transcript_text") or row.get("asr_text") or ""
            claims = decompose_claims(
                post_text,
                ocr_text,
                asr_text,
                snapshot=snapshot,
                backend=backend,
                max_claims=max_claims,
                vllm_base_url=vllm_base_url,
                vllm_model=vllm_model,
                vllm_api_key=vllm_api_key,
            )

            if claims:
                stats["posts_with_claims"] += 1
            stats["total_claims"] += len(claims)
            for cl in claims:
                stats["by_claim_type"][cl["claim_type"]] = stats["by_claim_type"].get(cl["claim_type"], 0) + 1
                stats["by_claim_source"][cl["claim_source"]] = stats["by_claim_source"].get(cl["claim_source"], 0) + 1

            out_record = {
                "sample_no": row.get("pilot_sample_no", idx),
                "post_id": row["post_id"],
                "platform": row.get("platform"),
                "product_category": row.get("product_category"),
                "domain": row.get("domain"),
                "media_uri": row.get("media_uri"),
                "post_url": row.get("post_url"),
                "claim_count": len(claims),
                "claims": claims,
            }
            fout.write(json.dumps(out_record, ensure_ascii=False) + "\n")

            if out_csv:
                post_prev = re.sub(r"\s+", " ", post_text).strip()[:280]
                ocr_prev = re.sub(r"\s+", " ", ocr_text).strip()[:280]
                targets = claims or [
                    {
                        "claim_id": "C0",
                        "claim_source": "post_text",
                        "claim_type": "",
                        "claim_text": "",
                        "matched_phrase_ids": [],
                    }
                ]
                for cl in targets:
                    csv_rows.append([
                        out_record["sample_no"],
                        row["post_id"],
                        row.get("platform") or "",
                        row.get("product_category") or "",
                        row.get("domain") or "",
                        row.get("media_uri") or "",
                        row.get("post_url") or "",
                        post_prev,
                        ocr_prev,
                        cl["claim_id"],
                        cl["claim_source"],
                        cl["claim_type"],
                        cl["claim_text"],
                        ",".join(cl["matched_phrase_ids"]),
                        "",  # label
                        "",  # regulation_reference
                        "",  # annotation_reason
                        "",  # annotator
                        "unreviewed",  # review_status
                    ])

    if out_csv:
        with out_csv.open("w", newline="", encoding="utf-8-sig") as fcsv:
            writer = csv.writer(fcsv)
            writer.writerow([
                "sample_no",
                "post_id",
                "platform",
                "product_category",
                "domain",
                "media_uri",
                "post_url",
                "post_text_preview",
                "ocr_text_preview",
                "claim_id",
                "claim_source",
                "claim_type",
                "claim_text",
                "matched_phrase_ids",
                "label",
                "regulation_reference",
                "annotation_reason",
                "annotator",
                "review_status",
            ])
            writer.writerows(csv_rows)

    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Decompose ad posts into atomic claims C1..Cn (T14 / T10).")
    ap.add_argument("--input", required=True, type=Path, help="Input JSONL (e.g. data/pilot_100/pilot_100_posts.jsonl)")
    ap.add_argument("--out-jsonl", required=True, type=Path)
    ap.add_argument("--out-csv", type=Path, default=None, help="Optional annotation CSV for Google Sheets/Excel")
    ap.add_argument("--dictionary", type=Path, default=Path("streaming/dictionaries/dictionary-v1.json"))
    ap.add_argument("--backend", choices=("rule", "vllm"), default="rule")
    ap.add_argument("--max-claims", type=int, default=8)
    ap.add_argument("--vllm-base-url", default=os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--vllm-model", default=os.environ.get("VLLM_MODEL", "Qwen/Qwen2.5-7B-Instruct-AWQ"))
    ap.add_argument("--vllm-api-key", default=os.environ.get("VLLM_API_KEY", "EMPTY"))
    args = ap.parse_args(argv)

    stats = run_batch(
        input_jsonl=args.input,
        out_jsonl=args.out_jsonl,
        out_csv=args.out_csv,
        dictionary_path=args.dictionary,
        backend=args.backend,
        max_claims=args.max_claims,
        vllm_base_url=args.vllm_base_url,
        vllm_model=args.vllm_model,
        vllm_api_key=args.vllm_api_key,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
