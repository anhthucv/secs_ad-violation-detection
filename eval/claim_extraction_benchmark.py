"""Claim Extraction Benchmark against finalized Gold dataset (`gold_labeled.csv`).

Evaluates how accurately atomic-claim extractors recover Gold claims from
`(post_text, ocr_text, asr_text)` across:
- `rule`: deterministic Stage 3 rule-based extractor (`ai.stage3.claim_decomposer`)
- `existing_machine`: pre-extracted claims inside `gold_1000.jsonl`
- OpenAI-compatible / vLLM endpoints (`name=model_id@base_url[|api_key_env]`)
- Gemini API endpoints (`name=model_id[|api_key_env]`)
- Saved prediction JSONLs (`name=path.jsonl`)

Matching uses exact optimal 1-to-1 maximum-weight bipartite matching (pure-Python
Hungarian algorithm) under:
- `exact`: normalized exact text match
- `f1_50`: multiset Token-F1 >= 0.50 (primary regime)
- `f1_70`: multiset Token-F1 >= 0.70
- `semantic` (optional `--semantic`): cosine similarity via `sentence-transformers`
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import os
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.stage3.claim_decomposer import (  # noqa: E402
    CLAIM_JSON_SCHEMA,
    CLAIM_TYPES,
    _classify_claim,
    _clean_clause,
    _jaccard,
    _norm_tokens,
    _parse_json_content,
    decompose_claims,
)
from streaming.dictionary import file_payload, parse_snapshot  # noqa: E402

VALID_SOURCES: tuple[str, ...] = ("post_text", "ocr_text", "asr_text")
GOLD_LABELS: tuple[str, ...] = (
    "COMPLIANT",
    "PROHIBITED_MEDICAL_CLAIM",
    "EXAGGERATED_ABSOLUTE_CLAIM",
    "MISLEADING_AUTHORITY_ENDORSEMENT",
    "METADATA_MISMATCH_OR_UNVERIFIED_REG",
    "NEI",
)
HARD_VIOLATION_LABELS: frozenset[str] = frozenset(
    {
        "PROHIBITED_MEDICAL_CLAIM",
        "EXAGGERATED_ABSOLUTE_CLAIM",
        "MISLEADING_AUTHORITY_ENDORSEMENT",
        "METADATA_MISMATCH_OR_UNVERIFIED_REG",
    }
)

_TOKEN_RE = re.compile(r"[0-9a-zA-Z\u00C0-\u1EFF]+")
_SOURCE_TIEBREAK = 1e-5

GEMINI_CLAIM_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "required": ["claims"],
    "properties": {
        "claims": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "required": ["claim_text", "claim_source", "claim_type", "source_quote"],
                "properties": {
                    "claim_text": {"type": "STRING"},
                    "claim_source": {"type": "STRING", "enum": list(VALID_SOURCES)},
                    "claim_type": {"type": "STRING", "enum": list(CLAIM_TYPES)},
                    "source_quote": {"type": "STRING"},
                },
            },
        }
    },
}


def _safe_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", name.strip()).strip("_")
    return cleaned or "model"


def _int_or_inf(value: Any) -> tuple[int, str]:
    text = str(value or "").strip()
    try:
        return (int(text), text)
    except ValueError:
        return (10**12, text)


def _prf(matched: int, extracted: int, gold: int) -> tuple[float, float, float]:
    precision = matched / extracted if extracted > 0 else 0.0
    recall = matched / gold if gold > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * q
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def tokenize_claim(text: str) -> list[str]:
    norm = unicodedata.normalize("NFKC", text or "").casefold()
    return _TOKEN_RE.findall(norm)


def normalize_claim_text(text: str) -> str:
    return " ".join(tokenize_claim(text))


def token_f1(pred_text: str, gold_text: str) -> float:
    p_toks = tokenize_claim(pred_text)
    g_toks = tokenize_claim(gold_text)
    if not p_toks or not g_toks:
        return 0.0
    overlap = sum((Counter(p_toks) & Counter(g_toks)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(p_toks)
    recall = overlap / len(g_toks)
    return 2.0 * precision * recall / (precision + recall)


def is_grounded_in_text(
    claim_text: str,
    source_text: str,
    min_token_containment: float = 0.70,
) -> bool:
    c_toks = tokenize_claim(claim_text)
    s_toks = tokenize_claim(source_text)
    if not c_toks or not s_toks:
        return False
    norm_claim = " ".join(c_toks)
    norm_src = " ".join(s_toks)
    if norm_claim in norm_src:
        return True
    overlap = sum((Counter(c_toks) & Counter(s_toks)).values())
    return (overlap / len(c_toks)) >= min_token_containment


def max_weight_bipartite_match(
    score_matrix: list[list[float]],
    threshold: float,
    *,
    tie_matrix: list[list[float]] | None = None,
) -> list[tuple[int, int, float]]:
    """Exact maximum-weight 1-to-1 matching via pure-Python Hungarian algorithm.

    Only edges with `score_matrix[i][j] >= threshold` are eligible. When
    `tie_matrix` is supplied, its values are added only to the internal
    optimization weight of eligible edges; the returned tuples always carry the
    raw `score_matrix[i][j]`.
    """
    n_rows = len(score_matrix)
    if n_rows == 0:
        return []
    n_cols = len(score_matrix[0]) if score_matrix[0] else 0
    if n_cols == 0:
        return []

    n = max(n_rows, n_cols)
    # 1-indexed cost matrix for classic O(n^3) Kuhn-Munkres minimization.
    # Eligible edges get cost = -effective_weight; disallowed/padded edges get 0.0.
    cost = [[0.0] * (n + 1) for _ in range(n + 1)]
    for i in range(n_rows):
        row = score_matrix[i]
        tie_row = tie_matrix[i] if tie_matrix is not None else None
        for j in range(n_cols):
            w = float(row[j])
            if w >= threshold:
                eff = w + (float(tie_row[j]) if tie_row is not None else 0.0)
                if eff <= 0.0:
                    # Preserve eligibility when threshold <= 0 and score is 0.
                    cost[i + 1][j + 1] = -1e-12
                else:
                    cost[i + 1][j + 1] = -eff

    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            cost_row = cost[i0]
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost_row[j] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    matched: list[tuple[int, int, float]] = []
    for j in range(1, n_cols + 1):
        i = p[j]
        if 1 <= i <= n_rows:
            raw_score = float(score_matrix[i - 1][j - 1])
            if raw_score >= threshold and cost[i][j] < 0.0:
                matched.append((i - 1, j - 1, raw_score))
    matched.sort(key=lambda item: item[1])
    return matched


def _normalize_claim_item(item: dict[str, Any], idx: int) -> dict[str, str] | None:
    text = str(item.get("claim_text") or item.get("text") or "").strip()
    if not text:
        return None
    source = str(item.get("claim_source") or item.get("source") or "post_text").strip()
    if source not in VALID_SOURCES:
        source = "post_text"
    ctype = str(item.get("claim_type") or item.get("type") or "").strip()
    if not ctype:
        ctype = _classify_claim(text, []) or "general_health_claim"
    claim_id = str(item.get("claim_id") or f"C{idx}").strip() or f"C{idx}"
    quote = str(item.get("source_quote") or "").strip()[:200]
    return {
        "claim_id": claim_id,
        "claim_text": text,
        "claim_source": source,
        "claim_type": ctype,
        "source_quote": quote,
    }


def _normalize_prediction_record(post_id: str, raw: dict[str, Any] | None) -> dict[str, Any]:
    if not raw:
        return {
            "post_id": post_id,
            "claims": [],
            "latency_ms": 0.0,
            "json_valid": False,
            "error": "missing_prediction",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
    claims_out: list[dict[str, str]] = []
    for idx, c in enumerate(raw.get("claims") or [], start=1):
        if isinstance(c, dict):
            norm = _normalize_claim_item(c, idx)
            if norm is not None:
                claims_out.append(norm)
    return {
        "post_id": post_id,
        "claims": claims_out,
        "latency_ms": float(raw.get("latency_ms") or 0.0),
        "json_valid": bool(raw.get("json_valid", True)),
        "error": raw.get("error"),
        "prompt_tokens": int(raw.get("prompt_tokens") or 0),
        "completion_tokens": int(raw.get("completion_tokens") or 0),
        "total_tokens": int(raw.get("total_tokens") or 0),
    }


def load_gold_dataset(
    gold_csv: Path,
    posts_jsonl: Path,
    *,
    filter_split: Path | None = None,
    dedup_gold: bool = True,
    include_empty_posts: bool = False,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load finalized Gold claims from `gold_labeled.csv` joined with full texts in `gold_1000.jsonl`."""
    if not gold_csv.is_file():
        raise FileNotFoundError(f"Gold CSV not found: {gold_csv}")
    if not posts_jsonl.is_file():
        raise FileNotFoundError(f"Posts JSONL not found: {posts_jsonl}")

    allowed_post_ids: set[str] | None = None
    if filter_split is not None:
        if not filter_split.is_file():
            raise FileNotFoundError(f"Filter split JSONL not found: {filter_split}")
        allowed_post_ids = set()
        with filter_split.open("r", encoding="utf-8-sig") as fsplit:
            for line in fsplit:
                stripped = line.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                pid = str(obj.get("post_id") or "").strip()
                if pid:
                    allowed_post_ids.add(pid)

    posts_by_id: dict[str, dict[str, Any]] = {}
    with posts_jsonl.open("r", encoding="utf-8-sig") as fposts:
        for line in fposts:
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            pid = str(obj.get("post_id") or "").strip()
            if pid:
                posts_by_id[pid] = obj

    grouped_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    with gold_csv.open("r", encoding="utf-8-sig", newline="") as fcsv:
        reader = csv.DictReader(fcsv)
        for raw_row in reader:
            row = {
                k.strip(): (v.strip() if isinstance(v, str) else "")
                for k, v in raw_row.items()
                if k is not None
            }
            if row.get("review_status", "").lower() != "reviewed":
                continue
            if row.get("post_scope", "") != "IN_SCOPE":
                continue
            pid = row.get("post_id", "")
            if not pid:
                continue
            if allowed_post_ids is not None and pid not in allowed_post_ids:
                continue
            grouped_rows[pid].append(row)

    dataset: list[dict[str, Any]] = []
    for pid, rows in grouped_rows.items():
        post = posts_by_id.get(pid)
        if post is None:
            continue

        gold_claims: list[dict[str, str]] = []
        seen_keys: set[tuple[str, str]] = set()
        for r in rows:
            label = r.get("label", "")
            text = r.get("claim_text", "")
            if not text or not label or label == "INVALID_CLAIM":
                continue
            source = r.get("claim_source", "") or "post_text"
            if source not in VALID_SOURCES:
                source = "post_text"
            if dedup_gold:
                key = (source, normalize_claim_text(text))
                if key in seen_keys:
                    continue
                seen_keys.add(key)
            gold_claims.append(
                {
                    "claim_id": r.get("claim_id", "") or f"C{len(gold_claims) + 1}",
                    "claim_text": text,
                    "claim_source": source,
                    "claim_type": r.get("claim_type", ""),
                    "label": label,
                }
            )

        if not include_empty_posts and not gold_claims:
            continue

        existing_claims: list[dict[str, str]] = []
        for idx, c in enumerate(post.get("claims") or [], start=1):
            if isinstance(c, dict):
                norm = _normalize_claim_item(c, idx)
                if norm is not None:
                    existing_claims.append(norm)

        first = rows[0]
        dataset.append(
            {
                "sample_no": first.get("sample_no") or post.get("sample_no") or "",
                "post_id": pid,
                "platform": first.get("platform") or post.get("platform") or "",
                "product_category": first.get("product_category") or post.get("product_category") or "",
                "domain": first.get("domain") or post.get("domain") or "",
                "post_text": str(post.get("post_text") or ""),
                "ocr_text": str(post.get("ocr_text") or ""),
                "asr_text": str(post.get("asr_text") or post.get("transcript_text") or ""),
                "existing_claims": existing_claims,
                "gold_claims": gold_claims,
            }
        )

    dataset.sort(key=lambda item: (_int_or_inf(item["sample_no"]), item["post_id"]))
    if limit is not None and limit >= 0:
        dataset = dataset[:limit]
    return dataset


def _build_extraction_prompts(
    post: dict[str, Any],
    max_claims: int,
) -> tuple[str, str]:
    system_prompt = (
        "Bạn là chuyên gia kiểm duyệt quảng cáo y tế/sức khỏe Việt Nam. "
        "Hãy tách văn bản quảng cáo từ cả 3 nguồn [POST_TEXT], [OCR_TEXT], [ASR_TEXT] "
        "thành danh sách các tuyên bố nguyên tử (atomic claims) có thể kiểm chứng pháp lý/y khoa. "
        "Quy tắc: "
        "(1) Mỗi claim chỉ chứa 1 khẳng định độc lập về công dụng, điều trị, hiệu quả, chứng nhận/chuyên gia, thành phần/xuất xứ hoặc khuyến cáo miễn trừ; "
        "(2) Trích đầy đủ từ cả POST_TEXT, OCR_TEXT (bỏ mảnh OCR vỡ chữ vô nghĩa), và ASR_TEXT (lời thoại video); "
        "(3) Bỏ qua giá bán, freeship, hotline, địa chỉ, lời chào, hashtag, và thông báo tuyển dụng nhân sự; "
        "(4) Gắn đúng claim_source ('post_text', 'ocr_text', hoặc 'asr_text') nơi chứa claim; "
        "(5) Không bịa thông tin, source_quote trích nguyên văn từ đoạn nguồn; "
        f"(6) Nếu bài không có tuyên bố nào thì trả về {{\"claims\": []}}; tối đa {max_claims} claim quan trọng nhất. "
        "Trả về duy nhất JSON object có key 'claims'."
    )
    blocks: list[str] = []
    for src in VALID_SOURCES:
        raw = str(post.get(src) or "").strip()
        if raw:
            blocks.append(f"[{src.upper()}]\n{raw[:3500]}")
    user_prompt = "\n\n".join(blocks) if blocks else "[POST_TEXT]\n"
    return system_prompt, user_prompt


def _postprocess_llm_claims(raw_claims: Any, max_claims: int) -> list[dict[str, str]]:
    if not isinstance(raw_claims, list):
        raise ValueError(f"Expected 'claims' list, got {type(raw_claims).__name__}")
    deduped: list[dict[str, str]] = []
    seen_toks: list[tuple[str, set[str]]] = []
    for item in raw_claims:
        if not isinstance(item, dict):
            continue
        text = _clean_clause(str(item.get("claim_text") or item.get("text") or ""))
        if len(text) < 6:
            continue
        source = str(item.get("claim_source") or item.get("source") or "post_text").strip()
        if source not in VALID_SOURCES:
            source = "post_text"
        toks = _norm_tokens(text)
        if any(prev_src == source and _jaccard(toks, prev_t) >= 0.75 for prev_src, prev_t in seen_toks):
            continue
        ctype = str(item.get("claim_type") or item.get("type") or "").strip()
        if ctype not in CLAIM_TYPES:
            ctype = _classify_claim(text, []) or "general_health_claim"
        quote = str(item.get("source_quote") or text).strip()[:200]
        deduped.append(
            {
                "claim_id": f"C{len(deduped) + 1}",
                "claim_text": text,
                "claim_source": source,
                "claim_type": ctype,
                "source_quote": quote,
            }
        )
        seen_toks.append((source, toks))
        if len(deduped) >= max_claims:
            break
    return deduped


def extract_rule_for_post(
    post: dict[str, Any],
    *,
    snapshot: Any,
    max_claims: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        raw_claims = decompose_claims(
            post["post_text"],
            post["ocr_text"],
            post["asr_text"],
            snapshot=snapshot,
            backend="rule",
            max_claims=max_claims,
        )
        claims = [
            norm
            for idx, c in enumerate(raw_claims, start=1)
            if (norm := _normalize_claim_item(c, idx)) is not None
        ]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "post_id": post["post_id"],
            "claims": claims,
            "latency_ms": round(latency_ms, 3),
            "json_valid": True,
            "error": None,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "post_id": post["post_id"],
            "claims": [],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "json_valid": False,
            "error": f"{type(exc).__name__}: {exc}",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }


def extract_existing_machine_for_post(post: dict[str, Any]) -> dict[str, Any]:
    return {
        "post_id": post["post_id"],
        "claims": list(post.get("existing_claims") or []),
        "latency_ms": 0.0,
        "json_valid": True,
        "error": None,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
) -> dict[str, Any]:
    req = Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8"))


def parse_openai_spec(spec: str) -> tuple[str, str, str, str]:
    """Parse `name=model_id@base_url[|api_key_env]`."""
    if "=" not in spec or "@" not in spec:
        raise ValueError(
            f"Invalid --openai-models spec {spec!r}; expected name=model_id@base_url[|api_key_env]"
        )
    name, rest = spec.split("=", 1)
    model_id, url_part = rest.split("@", 1)
    if "|" in url_part:
        base_url, env_name = url_part.split("|", 1)
        api_key = os.environ.get(env_name.strip(), "EMPTY")
    else:
        base_url = url_part
        api_key = os.environ.get("VLLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "EMPTY"
    return name.strip(), model_id.strip(), base_url.strip(), api_key


def parse_gemini_spec(spec: str) -> tuple[str, str, str]:
    """Parse `name=model_id[|api_key_env]`."""
    if "=" not in spec:
        raise ValueError(f"Invalid --gemini-models spec {spec!r}; expected name=model_id[|api_key_env]")
    name, rest = spec.split("=", 1)
    if "|" in rest:
        model_id, env_name = rest.split("|", 1)
        env_var = env_name.strip() or "GEMINI_API_KEY"
    else:
        model_id = rest
        env_var = "GEMINI_API_KEY"
    api_key = os.environ.get(env_var, "")
    return name.strip(), model_id.strip(), api_key


def parse_name_path_spec(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"Invalid --from-predictions spec {spec!r}; expected name=path.jsonl")
    name, path_str = spec.split("=", 1)
    return name.strip(), Path(path_str.strip())


def extract_openai_for_post(
    post: dict[str, Any],
    *,
    model_id: str,
    base_url: str,
    api_key: str,
    max_claims: int,
    timeout: float,
) -> dict[str, Any]:
    system_prompt, user_prompt = _build_extraction_prompts(post, max_claims)
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    base_payload: dict[str, Any] = {
        "model": model_id,
        "temperature": 0.0,
        "max_tokens": 2048,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    format_attempts: list[dict[str, Any] | None] = [
        {
            "type": "json_schema",
            "json_schema": {"name": "atomic_claims", "strict": True, "schema": CLAIM_JSON_SCHEMA},
        },
        {"type": "json_object"},
        None,
    ]

    t0 = time.perf_counter()
    body: dict[str, Any] | None = None
    last_err: str | None = None
    for fmt in format_attempts:
        payload = dict(base_payload)
        if fmt is not None:
            payload["response_format"] = fmt
        try:
            body = _http_post_json(url, payload, headers, timeout)
            break
        except HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:  # noqa: BLE001
                pass
            last_err = f"HTTPError {exc.code}: {err_body}"
            if exc.code in (400, 422) and fmt is not None:
                continue
            return {
                "post_id": post["post_id"],
                "claims": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "json_valid": False,
                "error": last_err,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }
        except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            return {
                "post_id": post["post_id"],
                "claims": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "json_valid": False,
                "error": f"{type(exc).__name__}: {exc}",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }

    latency_ms = (time.perf_counter() - t0) * 1000.0
    if body is None:
        return {
            "post_id": post["post_id"],
            "claims": [],
            "latency_ms": round(latency_ms, 3),
            "json_valid": False,
            "error": last_err or "empty_response",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

    usage = body.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))

    try:
        content = body["choices"][0]["message"]["content"]
        parsed = _parse_json_content(content)
        claims = _postprocess_llm_claims(parsed.get("claims"), max_claims=max_claims)
        return {
            "post_id": post["post_id"],
            "claims": claims,
            "latency_ms": round(latency_ms, 3),
            "json_valid": True,
            "error": None,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "post_id": post["post_id"],
            "claims": [],
            "latency_ms": round(latency_ms, 3),
            "json_valid": False,
            "error": f"{type(exc).__name__}: {exc}",
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }


def extract_gemini_for_post(
    post: dict[str, Any],
    *,
    model_id: str,
    api_key: str,
    max_claims: int,
    timeout: float,
) -> dict[str, Any]:
    if not api_key:
        return {
            "post_id": post["post_id"],
            "claims": [],
            "latency_ms": 0.0,
            "json_valid": False,
            "error": "missing_gemini_api_key",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
    system_prompt, user_prompt = _build_extraction_prompts(post, max_claims)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={api_key}"
    payload: dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": 2048,
            "responseMimeType": "application/json",
            "responseSchema": GEMINI_CLAIM_RESPONSE_SCHEMA,
        },
    }
    headers = {"Content-Type": "application/json"}

    t0 = time.perf_counter()
    try:
        body = _http_post_json(url, payload, headers, timeout)
    except HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:  # noqa: BLE001
            pass
        return {
            "post_id": post["post_id"],
            "claims": [],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "json_valid": False,
            "error": f"HTTPError {exc.code}: {err_body}",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
    except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return {
            "post_id": post["post_id"],
            "claims": [],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "json_valid": False,
            "error": f"{type(exc).__name__}: {exc}",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

    latency_ms = (time.perf_counter() - t0) * 1000.0
    usage = body.get("usageMetadata") or {}
    prompt_tokens = int(usage.get("promptTokenCount") or 0)
    completion_tokens = int(usage.get("candidatesTokenCount") or 0)
    total_tokens = int(usage.get("totalTokenCount") or (prompt_tokens + completion_tokens))

    try:
        parts = body["candidates"][0]["content"]["parts"]
        raw_text = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict))
        parsed = _parse_json_content(raw_text)
        claims = _postprocess_llm_claims(parsed.get("claims"), max_claims=max_claims)
        return {
            "post_id": post["post_id"],
            "claims": claims,
            "latency_ms": round(latency_ms, 3),
            "json_valid": True,
            "error": None,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "post_id": post["post_id"],
            "claims": [],
            "latency_ms": round(latency_ms, 3),
            "json_valid": False,
            "error": f"{type(exc).__name__}: {exc}",
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }


def load_saved_predictions(path: Path, dataset: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Saved predictions JSONL not found: {path}")
    by_id: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8-sig") as fin:
        for line in fin:
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            pid = str(obj.get("post_id") or "").strip()
            if pid:
                by_id[pid] = obj
    return [_normalize_prediction_record(post["post_id"], by_id.get(post["post_id"])) for post in dataset]


def _run_parallel(fn: Any, items: list[dict[str, Any]], workers: int) -> list[dict[str, Any]]:
    if workers <= 1 or len(items) <= 1:
        return [fn(item) for item in items]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))


def _compute_semantic_embeddings(
    texts: list[str],
    embed_model: str,
) -> dict[str, Any]:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "Option --semantic requires `sentence-transformers` (pip install sentence-transformers)."
        ) from exc

    unique = sorted({t for t in texts if t})
    if not unique:
        return {}
    model = SentenceTransformer(embed_model)
    vectors = model.encode(unique, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    return {text: vec for text, vec in zip(unique, vectors)}


def _score_matrix_lexical(
    preds: list[dict[str, str]],
    golds: list[dict[str, str]],
    mode: str,
) -> tuple[list[list[float]], list[list[float]]]:
    scores: list[list[float]] = []
    ties: list[list[float]] = []
    gold_norms = [normalize_claim_text(g["claim_text"]) for g in golds]
    for p in preds:
        p_norm = normalize_claim_text(p["claim_text"])
        p_src = p["claim_source"]
        s_row: list[float] = []
        t_row: list[float] = []
        for g, g_norm in zip(golds, gold_norms):
            if mode == "exact":
                val = 1.0 if (p_norm and p_norm == g_norm) else 0.0
            else:
                val = token_f1(p["claim_text"], g["claim_text"])
            s_row.append(val)
            t_row.append(_SOURCE_TIEBREAK if p_src == g["claim_source"] else 0.0)
        scores.append(s_row)
        ties.append(t_row)
    return scores, ties


def _score_matrix_semantic(
    preds: list[dict[str, str]],
    golds: list[dict[str, str]],
    embeddings: dict[str, Any],
) -> tuple[list[list[float]], list[list[float]]]:
    scores: list[list[float]] = []
    ties: list[list[float]] = []
    for p in preds:
        pv = embeddings.get(p["claim_text"])
        p_src = p["claim_source"]
        s_row: list[float] = []
        t_row: list[float] = []
        for g in golds:
            gv = embeddings.get(g["claim_text"])
            if pv is None or gv is None:
                val = 0.0
            else:
                val = float((pv * gv).sum())
            s_row.append(val)
            t_row.append(_SOURCE_TIEBREAK if p_src == g["claim_source"] else 0.0)
        scores.append(s_row)
        ties.append(t_row)
    return scores, ties


def _aggregate_regime(
    dataset: list[dict[str, Any]],
    preds_by_id: dict[str, dict[str, Any]],
    *,
    mode: str,
    threshold: float,
    embeddings: dict[str, Any] | None = None,
    collect_details: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    total_gold = 0
    total_ext = 0
    total_matched = 0
    source_matched = 0
    hard_gold = 0
    hard_matched = 0
    flag_gold = 0
    flag_matched = 0
    label_gold: Counter[str] = Counter()
    label_matched: Counter[str] = Counter()

    src_stats: dict[str, dict[str, int]] = {
        s: {"gold": 0, "extracted": 0, "matched": 0} for s in VALID_SOURCES
    }
    details: list[dict[str, Any]] = []

    for post in dataset:
        pid = post["post_id"]
        pred_rec = preds_by_id.get(pid) or _normalize_prediction_record(pid, None)
        preds = pred_rec["claims"]
        golds = post["gold_claims"]

        total_gold += len(golds)
        total_ext += len(preds)

        for g in golds:
            lbl = g["label"]
            label_gold[lbl] += 1
            if lbl in HARD_VIOLATION_LABELS:
                hard_gold += 1
            if lbl != "COMPLIANT":
                flag_gold += 1

        if mode == "semantic" and embeddings is not None:
            s_mat, t_mat = _score_matrix_semantic(preds, golds, embeddings)
        else:
            s_mat, t_mat = _score_matrix_lexical(preds, golds, mode)

        pairs = max_weight_bipartite_match(s_mat, threshold, tie_matrix=t_mat)
        total_matched += len(pairs)
        matched_gold_idx: set[int] = set()
        matched_pred_idx: set[int] = set()
        matched_entries: list[dict[str, Any]] = []

        for p_idx, g_idx, score in pairs:
            matched_pred_idx.add(p_idx)
            matched_gold_idx.add(g_idx)
            p = preds[p_idx]
            g = golds[g_idx]
            if p["claim_source"] == g["claim_source"]:
                source_matched += 1
            lbl = g["label"]
            label_matched[lbl] += 1
            if lbl in HARD_VIOLATION_LABELS:
                hard_matched += 1
            if lbl != "COMPLIANT":
                flag_matched += 1
            if collect_details:
                matched_entries.append(
                    {
                        "gold_claim_id": g["claim_id"],
                        "gold_label": lbl,
                        "gold_source": g["claim_source"],
                        "pred_source": p["claim_source"],
                        "score": round(score, 4),
                        "gold_text": g["claim_text"],
                        "pred_text": p["claim_text"],
                    }
                )

        # Per-source strict matching (predictions claiming source s vs Gold from source s)
        for s in VALID_SOURCES:
            s_preds = [p for p in preds if p["claim_source"] == s]
            s_golds = [g for g in golds if g["claim_source"] == s]
            src_stats[s]["gold"] += len(s_golds)
            src_stats[s]["extracted"] += len(s_preds)
            if s_preds and s_golds:
                if mode == "semantic" and embeddings is not None:
                    ss_mat, _ = _score_matrix_semantic(s_preds, s_golds, embeddings)
                else:
                    ss_mat, _ = _score_matrix_lexical(s_preds, s_golds, mode)
                s_pairs = max_weight_bipartite_match(ss_mat, threshold)
                src_stats[s]["matched"] += len(s_pairs)

        if collect_details:
            missed_entries = [
                {
                    "gold_claim_id": g["claim_id"],
                    "gold_label": g["label"],
                    "gold_source": g["claim_source"],
                    "gold_text": g["claim_text"],
                }
                for g_idx, g in enumerate(golds)
                if g_idx not in matched_gold_idx
            ]
            all_src_text = "\n".join(post.get(s, "") for s in VALID_SOURCES)
            spurious_entries = [
                {
                    "pred_claim_id": p["claim_id"],
                    "pred_source": p["claim_source"],
                    "pred_text": p["claim_text"],
                    "grounded_declared": is_grounded_in_text(
                        p["claim_text"], post.get(p["claim_source"], "")
                    ),
                    "grounded_any": is_grounded_in_text(p["claim_text"], all_src_text),
                }
                for p_idx, p in enumerate(preds)
                if p_idx not in matched_pred_idx
            ]
            details.append(
                {
                    "post_id": pid,
                    "sample_no": post["sample_no"],
                    "gold_count": len(golds),
                    "extracted_count": len(preds),
                    "matched_count": len(pairs),
                    "missed_count": len(missed_entries),
                    "spurious_count": len(spurious_entries),
                    "latency_ms": pred_rec["latency_ms"],
                    "json_valid": pred_rec["json_valid"],
                    "error": pred_rec["error"],
                    "matched": matched_entries,
                    "missed": missed_entries,
                    "spurious": spurious_entries,
                }
            )

    precision, recall, f1 = _prf(total_matched, total_ext, total_gold)
    by_source: dict[str, dict[str, Any]] = {}
    for s in VALID_SOURCES:
        g_cnt = src_stats[s]["gold"]
        e_cnt = src_stats[s]["extracted"]
        m_cnt = src_stats[s]["matched"]
        sp, sr, sf = _prf(m_cnt, e_cnt, g_cnt)
        by_source[s] = {
            "gold": g_cnt,
            "extracted": e_cnt,
            "matched": m_cnt,
            "missed": g_cnt - m_cnt,
            "spurious": e_cnt - m_cnt,
            "precision": round(sp, 4),
            "recall": round(sr, 4),
            "f1": round(sf, 4),
        }

    all_labels = list(GOLD_LABELS) + sorted(set(label_gold) - set(GOLD_LABELS))
    by_label_recall = {
        lbl: {
            "gold": label_gold[lbl],
            "matched": label_matched[lbl],
            "recall": round(label_matched[lbl] / label_gold[lbl], 4) if label_gold[lbl] else 0.0,
        }
        for lbl in all_labels
    }

    summary = {
        "threshold": threshold,
        "gold": total_gold,
        "extracted": total_ext,
        "matched": total_matched,
        "missed": total_gold - total_matched,
        "spurious": total_ext - total_matched,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "source_match_rate": round(source_matched / total_matched, 4) if total_matched else 0.0,
        "hard_violation_gold": hard_gold,
        "hard_violation_matched": hard_matched,
        "hard_violation_recall": round(hard_matched / hard_gold, 4) if hard_gold else 0.0,
        "flagged_or_nei_gold": flag_gold,
        "flagged_or_nei_matched": flag_matched,
        "flagged_or_nei_recall": round(flag_matched / flag_gold, 4) if flag_gold else 0.0,
        "by_label_recall": by_label_recall,
        "by_source": by_source,
    }
    return summary, details


def evaluate_model_predictions(
    model_name: str,
    dataset: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    *,
    semantic_embeddings: dict[str, Any] | None = None,
    semantic_threshold: float = 0.75,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    preds_by_id = {
        p["post_id"]: _normalize_prediction_record(p["post_id"], p) for p in predictions
    }

    exact_summary, _ = _aggregate_regime(dataset, preds_by_id, mode="exact", threshold=1.0)
    f1_50_summary, details = _aggregate_regime(
        dataset, preds_by_id, mode="f1_50", threshold=0.50, collect_details=True
    )
    f1_70_summary, _ = _aggregate_regime(dataset, preds_by_id, mode="f1_70", threshold=0.70)

    semantic_summary: dict[str, Any] | None = None
    if semantic_embeddings is not None:
        semantic_summary, _ = _aggregate_regime(
            dataset,
            preds_by_id,
            mode="semantic",
            threshold=semantic_threshold,
            embeddings=semantic_embeddings,
        )

    total_ext_claims = 0
    grounded_declared = 0
    grounded_any = 0
    latencies: list[float] = []
    json_valid_posts = 0
    error_count = 0
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0

    for post in dataset:
        rec = preds_by_id.get(post["post_id"]) or _normalize_prediction_record(post["post_id"], None)
        latencies.append(float(rec["latency_ms"]))
        if rec["json_valid"]:
            json_valid_posts += 1
        if rec["error"]:
            error_count += 1
        prompt_tokens += rec["prompt_tokens"]
        completion_tokens += rec["completion_tokens"]
        total_tokens += rec["total_tokens"]

        all_src_text = "\n".join(post.get(s, "") for s in VALID_SOURCES)
        for p in rec["claims"]:
            total_ext_claims += 1
            if is_grounded_in_text(p["claim_text"], post.get(p["claim_source"], "")):
                grounded_declared += 1
            if is_grounded_in_text(p["claim_text"], all_src_text):
                grounded_any += 1

    n_posts = len(dataset)
    total_gold_claims = sum(len(p["gold_claims"]) for p in dataset)

    sample_missed_violations: list[dict[str, str]] = []
    sample_ungrounded_spurious: list[dict[str, str]] = []
    for d in details:
        if len(sample_missed_violations) < 5:
            for m in d["missed"]:
                if m["gold_label"] in HARD_VIOLATION_LABELS:
                    sample_missed_violations.append(
                        {
                            "post_id": d["post_id"],
                            "gold_claim_id": m["gold_claim_id"],
                            "gold_label": m["gold_label"],
                            "gold_source": m["gold_source"],
                            "gold_text": m["gold_text"],
                        }
                    )
                    if len(sample_missed_violations) >= 5:
                        break
        if len(sample_ungrounded_spurious) < 5:
            for sp in d["spurious"]:
                if not sp["grounded_any"]:
                    sample_ungrounded_spurious.append(
                        {
                            "post_id": d["post_id"],
                            "pred_claim_id": sp["pred_claim_id"],
                            "pred_source": sp["pred_source"],
                            "pred_text": sp["pred_text"],
                        }
                    )
                    if len(sample_ungrounded_spurious) >= 5:
                        break

    model_summary: dict[str, Any] = {
        "model": model_name,
        "posts_evaluated": n_posts,
        "gold_claims": total_gold_claims,
        "extracted_claims": total_ext_claims,
        "avg_gold_per_post": round(total_gold_claims / n_posts, 2) if n_posts else 0.0,
        "avg_extracted_per_post": round(total_ext_claims / n_posts, 2) if n_posts else 0.0,
        "regimes": {
            "exact": exact_summary,
            "f1_50": f1_50_summary,
            "f1_70": f1_70_summary,
        },
        "grounding": {
            "declared_source_grounded": grounded_declared,
            "declared_source_grounding_rate": round(grounded_declared / total_ext_claims, 4)
            if total_ext_claims
            else 0.0,
            "any_source_grounded": grounded_any,
            "any_source_grounding_rate": round(grounded_any / total_ext_claims, 4)
            if total_ext_claims
            else 0.0,
        },
        "json_valid_posts": json_valid_posts,
        "json_valid_rate": round(json_valid_posts / n_posts, 4) if n_posts else 0.0,
        "error_count": error_count,
        "latency_ms": {
            "mean": round(sum(latencies) / n_posts, 2) if n_posts else 0.0,
            "p50": round(_percentile(latencies, 0.50), 2),
            "p95": round(_percentile(latencies, 0.95), 2),
        },
        "tokens": {
            "prompt": prompt_tokens,
            "completion": completion_tokens,
            "total": total_tokens,
        },
        "samples": {
            "missed_violations": sample_missed_violations,
            "ungrounded_spurious": sample_ungrounded_spurious,
        },
    }
    if semantic_summary is not None:
        model_summary["regimes"]["semantic"] = semantic_summary
    return model_summary, details


def _md_cell(text: str, max_len: int = 160) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "")).replace("|", "\\|").strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 1] + "…"
    return cleaned


def render_markdown_report(
    *,
    meta: dict[str, Any],
    summaries: list[dict[str, Any]],
) -> str:
    has_semantic = any("semantic" in s["regimes"] for s in summaries)
    lines: list[str] = [
        "# Claim Extraction Benchmark Report",
        "",
        "## 1. Dataset & Configuration",
        "",
        f"- **Gold CSV:** `{meta['gold_csv']}`",
        f"- **Posts JSONL:** `{meta['posts_jsonl']}`",
        f"- **Filter Split:** `{meta['filter_split'] or 'none (all reviewed IN_SCOPE posts)'}`",
        f"- **Posts Evaluated:** `{meta['posts_evaluated']}`",
        f"- **Gold Claims:** `{meta['gold_claims']}` (`post_text`: `{meta['gold_by_source']['post_text']}`, `ocr_text`: `{meta['gold_by_source']['ocr_text']}`, `asr_text`: `{meta['gold_by_source']['asr_text']}`)",
        f"- **Hard Violations (4 classes):** `{meta['hard_violation_gold']}` | **Flagged + NEI (5 classes):** `{meta['flagged_or_nei_gold']}`",
        f"- **max_claims:** `{meta['max_claims']}` | **dedup_gold:** `{meta['dedup_gold']}`",
        "",
        "## 2. Overall Comparison (Hungarian 1-to-1 Matching)",
        "",
    ]

    headers = [
        "Model",
        "Gold",
        "Extracted",
        "Matched@0.5",
        "Missed",
        "Spurious",
        "P@0.5",
        "R@0.5",
        "F1@0.5",
        "F1@0.7",
        "Exact F1",
    ]
    if has_semantic:
        headers.append("Sem F1")
    headers.extend(
        [
            "Viol.R@0.5 (4-cls)",
            "Flag+NEI R@0.5",
            "Grounding% (decl/any)",
            "JSON%",
            "Latency ms/post",
        ]
    )
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    for s in summaries:
        f50 = s["regimes"]["f1_50"]
        f70 = s["regimes"]["f1_70"]
        ex = s["regimes"]["exact"]
        g = s["grounding"]
        row = [
            f"`{s['model']}`",
            str(f50["gold"]),
            str(f50["extracted"]),
            str(f50["matched"]),
            str(f50["missed"]),
            str(f50["spurious"]),
            f"{f50['precision']*100:.1f}%",
            f"{f50['recall']*100:.1f}%",
            f"{f50['f1']*100:.1f}%",
            f"{f70['f1']*100:.1f}%",
            f"{ex['f1']*100:.1f}%",
        ]
        if has_semantic:
            sem = s["regimes"].get("semantic")
            row.append(f"{sem['f1']*100:.1f}%" if sem else "n/a")
        row.extend(
            [
                f"{f50['hard_violation_recall']*100:.1f}%",
                f"{f50['flagged_or_nei_recall']*100:.1f}%",
                f"{g['declared_source_grounding_rate']*100:.1f}% / {g['any_source_grounding_rate']*100:.1f}%",
                f"{s['json_valid_rate']*100:.1f}%",
                f"{s['latency_ms']['mean']:.1f}",
            ]
        )
        lines.append("| " + " | ".join(row) + " |")

    lines.extend(
        [
            "",
            "## 3. Per-Source Breakdown (`Token-F1 >= 0.50`)",
            "",
            "| Model | Source | Gold | Extracted | Matched | P | R | F1 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for s in summaries:
        by_src = s["regimes"]["f1_50"]["by_source"]
        for src in VALID_SOURCES:
            st = by_src[src]
            lines.append(
                f"| `{s['model']}` | `{src}` | {st['gold']} | {st['extracted']} | {st['matched']} "
                f"| {st['precision']*100:.1f}% | {st['recall']*100:.1f}% | {st['f1']*100:.1f}% |"
            )

    lines.extend(
        [
            "",
            "## 4. Per-Label Gold Recall (`Token-F1 >= 0.50`)",
            "",
            "| Model | " + " | ".join(GOLD_LABELS) + " |",
            "| --- | " + " | ".join(["---:"] * len(GOLD_LABELS)) + " |",
        ]
    )
    for s in summaries:
        by_lbl = s["regimes"]["f1_50"]["by_label_recall"]
        cells = [
            f"{by_lbl[lbl]['recall']*100:.1f}% ({by_lbl[lbl]['matched']}/{by_lbl[lbl]['gold']})"
            if lbl in by_lbl
            else "n/a"
            for lbl in GOLD_LABELS
        ]
        lines.append(f"| `{s['model']}` | " + " | ".join(cells) + " |")

    lines.extend(["", "## 5. Sample Errors (`Token-F1 >= 0.50`)", ""])
    for s in summaries:
        lines.append(f"### `{s['model']}`")
        lines.append("")
        missed_v = s["samples"]["missed_violations"]
        if missed_v:
            lines.append("**Missed Hard Violation Claims (up to 5):**")
            for item in missed_v:
                lines.append(
                    f"- `{item['post_id']}` `{item['gold_claim_id']}` "
                    f"[{item['gold_source']}][{item['gold_label']}]: {_md_cell(item['gold_text'])}"
                )
        else:
            lines.append("**Missed Hard Violation Claims:** None")
        lines.append("")
        ungr = s["samples"]["ungrounded_spurious"]
        if ungr:
            lines.append("**Ungrounded Spurious Claims (up to 5):**")
            for item in ungr:
                lines.append(
                    f"- `{item['post_id']}` `{item['pred_claim_id']}` "
                    f"[{item['pred_source']}]: {_md_cell(item['pred_text'])}"
                )
        else:
            lines.append("**Ungrounded Spurious Claims:** None")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def run_claim_benchmark(
    *,
    gold_csv: Path,
    posts_jsonl: Path,
    out_dir: Path,
    dictionary_path: Path = Path("streaming/dictionaries/dictionary-v1.json"),
    filter_split: Path | None = None,
    builtins: list[str] | None = None,
    openai_models: list[str] | None = None,
    gemini_models: list[str] | None = None,
    from_predictions: list[str] | None = None,
    max_claims: int = 15,
    limit: int | None = None,
    workers: int = 1,
    timeout: float = 90.0,
    dedup_gold: bool = True,
    include_empty_posts: bool = False,
    semantic: bool = False,
    embed_model: str = "intfloat/multilingual-e5-small",
    semantic_threshold: float = 0.75,
) -> dict[str, Any]:
    builtins = list(builtins or [])
    openai_models = list(openai_models or [])
    gemini_models = list(gemini_models or [])
    from_predictions = list(from_predictions or [])

    if not (builtins or openai_models or gemini_models or from_predictions):
        builtins = ["rule", "existing_machine"]

    dataset = load_gold_dataset(
        gold_csv,
        posts_jsonl,
        filter_split=filter_split,
        dedup_gold=dedup_gold,
        include_empty_posts=include_empty_posts,
        limit=limit,
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    predictions_by_model: dict[str, list[dict[str, Any]]] = {}

    if builtins:
        snapshot = None
        if "rule" in builtins:
            snapshot = parse_snapshot(file_payload(dictionary_path))
        for b in builtins:
            if b == "rule":
                predictions_by_model["rule"] = [
                    extract_rule_for_post(post, snapshot=snapshot, max_claims=max_claims)
                    for post in dataset
                ]
            elif b == "existing_machine":
                predictions_by_model["existing_machine"] = [
                    extract_existing_machine_for_post(post) for post in dataset
                ]
            else:
                raise ValueError(f"Unsupported builtin extractor: {b}")

    for spec in openai_models:
        name, model_id, base_url, api_key = parse_openai_spec(spec)
        predictions_by_model[name] = _run_parallel(
            lambda post, m=model_id, u=base_url, k=api_key: extract_openai_for_post(
                post,
                model_id=m,
                base_url=u,
                api_key=k,
                max_claims=max_claims,
                timeout=timeout,
            ),
            dataset,
            workers=workers,
        )

    for spec in gemini_models:
        name, model_id, api_key = parse_gemini_spec(spec)
        predictions_by_model[name] = _run_parallel(
            lambda post, m=model_id, k=api_key: extract_gemini_for_post(
                post,
                model_id=m,
                api_key=k,
                max_claims=max_claims,
                timeout=timeout,
            ),
            dataset,
            workers=workers,
        )

    for spec in from_predictions:
        name, path = parse_name_path_spec(spec)
        predictions_by_model[name] = load_saved_predictions(path, dataset)

    semantic_embeddings: dict[str, Any] | None = None
    if semantic:
        all_texts: list[str] = []
        for post in dataset:
            all_texts.extend(g["claim_text"] for g in post["gold_claims"])
        for preds in predictions_by_model.values():
            for rec in preds:
                all_texts.extend(c["claim_text"] for c in rec["claims"])
        semantic_embeddings = _compute_semantic_embeddings(all_texts, embed_model)

    gold_by_source = Counter(
        g["claim_source"] for post in dataset for g in post["gold_claims"]
    )
    meta: dict[str, Any] = {
        "gold_csv": str(gold_csv),
        "posts_jsonl": str(posts_jsonl),
        "filter_split": str(filter_split) if filter_split else None,
        "posts_evaluated": len(dataset),
        "gold_claims": sum(len(post["gold_claims"]) for post in dataset),
        "gold_by_source": {s: gold_by_source[s] for s in VALID_SOURCES},
        "hard_violation_gold": sum(
            1
            for post in dataset
            for g in post["gold_claims"]
            if g["label"] in HARD_VIOLATION_LABELS
        ),
        "flagged_or_nei_gold": sum(
            1 for post in dataset for g in post["gold_claims"] if g["label"] != "COMPLIANT"
        ),
        "max_claims": max_claims,
        "dedup_gold": dedup_gold,
        "include_empty_posts": include_empty_posts,
        "semantic": semantic,
        "embed_model": embed_model if semantic else None,
        "semantic_threshold": semantic_threshold if semantic else None,
    }

    summaries: list[dict[str, Any]] = []
    for model_name, preds in predictions_by_model.items():
        safe = _safe_name(model_name)
        (out_dir / f"predictions_{safe}.jsonl").write_text(
            "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in preds),
            encoding="utf-8",
        )
        summary, details = evaluate_model_predictions(
            model_name,
            dataset,
            preds,
            semantic_embeddings=semantic_embeddings,
            semantic_threshold=semantic_threshold,
        )
        (out_dir / f"details_{safe}.jsonl").write_text(
            "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in details),
            encoding="utf-8",
        )
        summaries.append(summary)

    payload = {"meta": meta, "models": summaries}
    (out_dir / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "benchmark_claims.md").write_text(
        render_markdown_report(meta=meta, summaries=summaries),
        encoding="utf-8",
    )
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Benchmark atomic claim extraction models against finalized gold_labeled.csv."
    )
    ap.add_argument("--gold-csv", type=Path, default=Path("data/gold_1000/gold_labeled.csv"))
    ap.add_argument("--posts-jsonl", type=Path, default=Path("data/gold_1000/gold_1000.jsonl"))
    ap.add_argument("--filter-split", type=Path, default=None, help="Optional split JSONL to restrict post_ids.")
    ap.add_argument(
        "--dictionary",
        type=Path,
        default=Path("streaming/dictionaries/dictionary-v1.json"),
    )
    ap.add_argument(
        "--builtin",
        nargs="*",
        choices=["rule", "existing_machine"],
        default=[],
        help="Built-in extractors. Defaults to `rule existing_machine` if no extractor flags are given.",
    )
    ap.add_argument(
        "--openai-models",
        nargs="*",
        default=[],
        help="OpenAI/vLLM endpoints formatted as name=model_id@base_url[|api_key_env].",
    )
    ap.add_argument(
        "--gemini-models",
        nargs="*",
        default=[],
        help="Gemini API models formatted as name=model_id[|api_key_env].",
    )
    ap.add_argument(
        "--from-predictions",
        nargs="*",
        default=[],
        help="Saved prediction JSONLs formatted as name=path.jsonl.",
    )
    ap.add_argument(
        "--max-claims",
        type=int,
        default=15,
        help="Maximum extracted claims per post (default 15 to match Gold density).",
    )
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=90.0)
    ap.add_argument("--no-dedup-gold", action="store_true")
    ap.add_argument("--include-empty-posts", action="store_true")
    ap.add_argument("--semantic", action="store_true")
    ap.add_argument("--embed-model", default="intfloat/multilingual-e5-small")
    ap.add_argument("--semantic-threshold", type=float, default=0.75)
    ap.add_argument("--out-dir", type=Path, default=Path("ai/outputs/claim_benchmark"))
    args = ap.parse_args(argv)

    result = run_claim_benchmark(
        gold_csv=args.gold_csv,
        posts_jsonl=args.posts_jsonl,
        out_dir=args.out_dir,
        dictionary_path=args.dictionary,
        filter_split=args.filter_split,
        builtins=args.builtin,
        openai_models=args.openai_models,
        gemini_models=args.gemini_models,
        from_predictions=args.from_predictions,
        max_claims=args.max_claims,
        limit=args.limit,
        workers=args.workers,
        timeout=args.timeout,
        dedup_gold=not args.no_dedup_gold,
        include_empty_posts=args.include_empty_posts,
        semantic=args.semantic,
        embed_model=args.embed_model,
        semantic_threshold=args.semantic_threshold,
    )
    print(
        json.dumps(
            {
                "out_dir": str(args.out_dir),
                "posts_evaluated": result["meta"]["posts_evaluated"],
                "gold_claims": result["meta"]["gold_claims"],
                "models": [
                    {
                        "model": m["model"],
                        "extracted": m["extracted_claims"],
                        "f1_50": m["regimes"]["f1_50"]["f1"],
                        "f1_70": m["regimes"]["f1_70"]["f1"],
                        "exact_f1": m["regimes"]["exact"]["f1"],
                        "hard_violation_recall": m["regimes"]["f1_50"]["hard_violation_recall"],
                        "grounding_any": m["grounding"]["any_source_grounding_rate"],
                    }
                    for m in result["models"]
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
