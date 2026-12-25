"""Bổ sung transcript ASR và các claim còn thiếu cho sheet gán nhãn, không đụng tới dòng cũ.

    asr     chép lời video của các bài có trong sheet  -> --asr-jsonl
    claims  tách lại claim, chỉ xuất claim CHƯA có     -> --out-csv (cùng cột với sheet, dán nối xuống cuối)

Cả hai bước ghi kết quả từng bài: bị ngắt giữa chừng thì chạy lại đúng lệnh cũ để làm tiếp.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.stage3.claim_decomposer import (  # noqa: E402
    _classify_claim, _jaccard, _norm_tokens, decompose_claims,
)
from ai.stage3.enrichment import run_asr_for_post  # noqa: E402
from streaming.dictionary import file_payload, parse_snapshot  # noqa: E402
from streaming.normalization import normalize  # noqa: E402

POST_COLUMNS = (
    "sample_no", "post_url", "post_id", "platform", "product_category", "domain", "media_uri",
    "post_text_preview", "ocr_text_preview", "post_scope", "missing_warning",
)
SKIP_SCOPES = {"NOT_AD", "OUT_OF_SCOPE"}
CHUNK_CHARS = 1200
CHUNK_OVERLAP_WORDS = 15
MAX_CONSECUTIVE_ERRORS = 5

_PROMO_RE = re.compile(
    r"\b\d+\s*(?:k|đ|vnđ|đồng|nghìn|ngàn)\b|\bmua\s+\d+|\btặng\s+\d+|\bship\b|\b(?:giá|ưu đãi|khuyến mãi|voucher|combo)\b", re.I)
# tuyên bố về lợi ích hoặc độ an toàn của sản phẩm mà bộ từ khóa của stage 3 không có
_BENEFIT_RE = re.compile(
    r"\b(?:giúp|hỗ trợ|cải thiện|chữa|trị|khỏi|ngăn|phòng|bổ (?:thận|gan|máu|não|khí|huyết)|tráng dương|thanh lọc|giải độc|đào thải|"
    r"làm chậm|giảm ngay|tăng (?:cường|gấp|chất lượng)|gấp .{1,25}lần|hiệu quả|công dụng|tác dụng|an toàn|lành tính|thần dược|thần kỳ)\b", re.I)
_HEALTH_FACT_RE = re.compile(
    r"\b(?:dấu hiệu|biểu hiện|triệu chứng|nguyên nhân)\b|\bcó thể (?:dẫn đến|gây|gặp)\b|\bmỗi năm\b|\bđộ tuổi\b", re.I)


def read_sheet(path: Path) -> tuple[list[str], dict[str, list[dict[str, str]]]]:
    """Trả về (header, {post_id: các dòng claim})."""
    with path.open(encoding="utf-8-sig", newline="") as fin:
        reader = csv.reader(fin)
        header = next(reader)
        missing = {"post_id", "claim_id", "claim_text"} - set(header)
        if missing:
            raise SystemExit(f"Sheet thiếu cột: {sorted(missing)}")
        by_post: dict[str, list[dict[str, str]]] = {}
        for values in reader:
            row = dict(zip(header, values))
            if row.get("post_id"):
                by_post.setdefault(row["post_id"], []).append(row)
    return header, by_post


def read_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    """{post_id: dòng cuối cùng của bài đó}."""
    if not path.is_file():
        return {}
    lines = path.read_text(encoding="utf-8-sig").split("\n")
    return {row["post_id"]: row for row in (json.loads(line) for line in lines if line.strip())}


def drop_partial_line(path: Path) -> None:
    """Bỏ dòng cuối bị cụt của file kết quả do lần chạy trước bị ngắt giữa lúc ghi."""
    if path.is_file():
        data = path.read_bytes()
        if not data.endswith(b"\n"):
            path.write_bytes(data[: data.rfind(b"\n") + 1])


def load_posts(path: Path, wanted: Iterable[str]) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        raise SystemExit(f"Không thấy file bài viết: {path}")
    posts = read_jsonl(path)
    found = {pid: posts[pid] for pid in wanted if pid in posts}
    if not found:
        raise SystemExit("Không bài nào trong sheet khớp post_id với file bài viết")
    return found


def run_resumable(todo: list[str], work: Callable[[str], dict[str, Any]], out: Path, workers: int) -> int:
    """Ghi từng kết quả ngay khi xong; dừng sớm khi lỗi liên tiếp. Trả về số bài lỗi."""
    out.parent.mkdir(parents=True, exist_ok=True)

    def safe(pid: str) -> dict[str, Any]:
        try:
            return work(pid)
        except Exception as exc:  # một bài lỗi không được làm mất các bài khác
            return {"post_id": pid, "error": f"{type(exc).__name__}: {exc}"}

    errors = streak = 0
    with out.open("a", encoding="utf-8", newline="\n") as fout, ThreadPoolExecutor(workers) as pool:
        for done, result in enumerate(pool.map(safe, todo), start=1):
            if "error" in result:
                errors, streak = errors + 1, streak + 1
                print(f"  lỗi {result['post_id']}: {result['error']}", file=sys.stderr)
                if streak >= MAX_CONSECUTIVE_ERRORS:
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise SystemExit(f"Dừng vì lỗi {streak} bài liên tiếp. Sửa lỗi rồi chạy lại lệnh cũ để làm tiếp.")
                continue
            streak = 0
            fout.write(json.dumps(result, ensure_ascii=False) + "\n")
            fout.flush()
            if done % 25 == 0:
                print(f"  {done}/{len(todo)}", file=sys.stderr)
    return errors


def transcribe_post(post: dict[str, Any], model_dir: str, device: str, compute: str, base: Path | None) -> dict[str, Any]:
    if base:  # có thư mục media thì đọc file tại chỗ, không cần MinIO
        post = {k: v for k, v in post.items() if k not in ("media_uri", "media_items")}
    result = run_asr_for_post(post, model_dir=model_dir, device=device, compute_type=compute, base_dir=base)
    if result["asr_status"] == "error":
        raise RuntimeError(result["asr_error"])
    return {"post_id": post["post_id"], **result}


def chunks(text: str) -> list[str]:
    """Cắt theo từ, có gối đầu để không cắt đôi một claim; transcript không có dấu câu để cắt theo câu."""
    words, out, start = text.split(), [], 0
    while start < len(words):
        end, size = start, 0
        while end < len(words) and (end == start or size + len(words[end]) < CHUNK_CHARS):
            size += len(words[end]) + 1
            end += 1
        out.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = max(start + 1, end - CHUNK_OVERLAP_WORDS)
    return out


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def llm_claims(text: str, source: str, snapshot: Any, vllm: dict[str, Any]) -> list[dict[str, Any]]:
    """Gọi vLLM cho một đoạn. JSON bị cắt vì quá dài thì chia đôi đoạn; bỏ claim có trích dẫn không nằm trong nguồn."""
    try:
        found = decompose_claims(**{"post_text": "", source: text}, snapshot=snapshot, backend="vllm", max_claims=15, **vllm)
    except json.JSONDecodeError:
        words = text.split()
        if len(words) < 40:
            raise
        half = len(words) // 2
        return [c for part in (words[:half], words[half:]) for c in llm_claims(" ".join(part), source, snapshot, vllm)]
    # decompose_claims cắt source_quote còn 200 ký tự nên so phần đầu là đủ
    haystack = _flat(normalize(text, snapshot.replacements))
    return [{**c, "claim_source": source} for c in found if _flat(c["source_quote"]) in haystack]


def is_covered(claim: dict[str, Any], known: list[set[str]]) -> bool:
    """Claim đã có: gần trùng, hoặc câu của nó nằm gọn trong một claim đã có."""
    for text in (claim["claim_text"], claim["source_quote"]):
        tokens = _norm_tokens(text)
        if not tokens or any(_jaccard(tokens, old) >= 0.70 or len(tokens & old) / len(tokens) >= 0.85 for old in known):
            return True
    return False


def new_claims(texts: dict[str, str], existing: list[str], snapshot: Any, vllm: dict[str, Any] | None) -> list[dict[str, Any]]:
    found = decompose_claims(texts["post_text"], texts["ocr_text"], "", snapshot=snapshot, backend="rule", max_claims=10_000)
    if vllm is not None:
        for source, text in texts.items():
            for chunk in chunks(text):
                found += llm_claims(chunk, source, snapshot, vllm)
    known = [_norm_tokens(text) for text in existing]
    kept = []
    for claim in found:
        if not is_covered(claim, known):
            kept.append(claim)
            known.append(_norm_tokens(claim["claim_text"]))
    return kept

_ORIGIN_RE = re.compile(r"\b(?:nhập khẩu|xuất xứ|không chứa)\b", re.I)
RISKY_TYPES = ("medical_treatment", "efficacy_exaggeration", "authority_certification")


def polish(claim: dict[str, Any]) -> dict[str, Any] | None:
    """Bỏ giá bán, mô tả cảm quan, kiến thức bệnh học; gán lại claim_type vì vLLM hay chọn sai."""
    text = claim["claim_text"]
    claim_type = _classify_claim(text, claim["matched_phrase_ids"])
    if _PROMO_RE.search(text) and claim_type not in RISKY_TYPES:
        return None
    if text.startswith(".") or len(text.split()) < 4:  # mảnh câu OCR
        return None
    benefit = _BENEFIT_RE.search(text)
    if not benefit and (claim_type is None or _HEALTH_FACT_RE.search(text)):
        return None
    if claim_type == "ingredient_origin" and not (benefit or _ORIGIN_RE.search(text)):  # liệt kê thành phần
        return None
    return {**claim, "claim_type": claim_type or "general_health_claim"}


def most_useful(claims: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Giữ `limit` claim: loại dễ vi phạm trước, rồi lời nói trong video (sheet chưa có), rồi phần còn lại."""
    ranked = sorted(claims, key=lambda c: (c["claim_type"] not in RISKY_TYPES, c["claim_source"] != "asr_text"))[:limit]
    return [c for c in claims if any(c is kept for kept in ranked)]


def sheet_rows(header: list[str], old_rows: list[dict[str, str]], claims: list[dict[str, Any]]) -> list[list[str]]:
    shared = {c: next((r[c] for r in old_rows if r.get(c)), "") for c in POST_COLUMNS}
    last = max((int(m[1]) for r in old_rows if (m := re.fullmatch(r"C(\d+)", r["claim_id"]))), default=0)
    out = []
    for number, claim in enumerate(claims, start=last + 1):
        row = {
            **shared,
            "claim_id": f"C{number}",
            "claim_source": claim["claim_source"],
            "claim_type": claim["claim_type"],
            "claim_text": claim["claim_text"],
            "matched_phrase_ids": ",".join(claim["matched_phrase_ids"]),
            "review_status": "unreviewed",
        }
        out.append([row.get(column, "") for column in header])
    return out


def cmd_asr(args: argparse.Namespace) -> int:
    _, sheet = read_sheet(args.sheet)
    posts = load_posts(args.posts, sheet)
    drop_partial_line(args.asr_jsonl)
    done = read_jsonl(args.asr_jsonl)
    todo = [pid for pid in posts if pid not in done][: args.limit]
    print(f"{len(sheet)} bài trong sheet, {len(posts)} bài có dữ liệu, {len(todo)} bài cần chạy ASR", file=sys.stderr)
    errors = run_resumable(
        todo,
        lambda pid: transcribe_post(posts[pid], args.whisper_model_dir, args.whisper_device, args.whisper_compute_type, args.media_base_dir),
        args.asr_jsonl,
        workers=1,
    )
    results = [row for pid, row in read_jsonl(args.asr_jsonl).items() if pid in sheet]
    print(json.dumps({
        "by_asr_status": Counter(r["asr_status"] for r in results),
        "with_speech": sum(bool(r["asr_text"]) for r in results),
        "audio_minutes": round(sum(r["audio_seconds"] for r in results) / 60, 1),
        "errors": errors,
        "missing_from_posts_file": len(sheet) - len(posts),
    }, ensure_ascii=False, indent=2))
    return 1 if errors else 0


def cmd_claims(args: argparse.Namespace) -> int:
    header, sheet = read_sheet(args.sheet)
    posts = load_posts(args.posts, sheet)
    asr = read_jsonl(args.asr_jsonl)
    snapshot = parse_snapshot(file_payload(args.dictionary))
    vllm = None if args.rule_only else {
        "vllm_base_url": args.vllm_base_url, "vllm_model": args.vllm_model,
        "vllm_api_key": args.vllm_api_key, "timeout": args.vllm_timeout,
    }
    in_scope = [pid for pid in posts if not any(r.get("post_scope") in SKIP_SCOPES for r in sheet[pid])]
    texts, keys = {}, {}
    for pid in in_scope:
        post = posts[pid]
        spoken = (asr.get(pid) or {}).get("asr_text") or post.get("transcript_text") or ""
        texts[pid] = {"post_text": post.get("post_text") or "", "ocr_text": post.get("ocr_text") or "", "asr_text": spoken}
        # có thêm ASR/OCR hoặc đổi chế độ thì tách lại bài đó
        keys[pid] = hashlib.sha1(json.dumps([texts[pid], args.rule_only], sort_keys=True).encode()).hexdigest()
    cache = args.out_csv.with_suffix(".cache.jsonl")
    drop_partial_line(cache)
    done = read_jsonl(cache)
    todo = [pid for pid in in_scope if pid not in done or done[pid]["key"] != keys[pid]][: args.limit]
    print(f"{len(in_scope)} bài trong phạm vi, {len(todo)} bài cần tách claim", file=sys.stderr)

    def work(pid: str) -> dict[str, Any]:
        existing = [r["claim_text"] for r in sheet[pid] if r["claim_text"]]
        return {"post_id": pid, "key": keys[pid], "claims": new_claims(texts[pid], existing, snapshot, vllm)}

    errors = run_resumable(todo, work, cache, workers=1 if args.rule_only else args.workers)
    done = read_jsonl(cache)
    raw = {pid: done[pid]["claims"] for pid in in_scope if pid in done}
    clean = {pid: [kept for claim in claims if (kept := polish(claim))] for pid, claims in raw.items()}
    selected = {pid: most_useful(claims, args.max_new) for pid, claims in clean.items()}
    with args.out_csv.open("w", encoding="utf-8-sig", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerow(header)
        for pid, claims in selected.items():
            writer.writerows(sheet_rows(header, sheet[pid], claims))
    print(json.dumps({
        "existing_claims": sum(len(rows) for rows in sheet.values()),
        "new_claims": sum(map(len, selected.values())),
        "posts_processed": len(selected),
        "dropped_as_noise": sum(map(len, raw.values())) - sum(map(len, clean.values())),
        "dropped_over_max_new": sum(map(len, clean.values())) - sum(map(len, selected.values())),
        "new_by_source": Counter(c["claim_source"] for claims in selected.values() for c in claims),
        "posts_with_new_claims": sum(bool(claims) for claims in selected.values()),
        "skipped_out_of_scope": len(posts) - len(in_scope),
        "posts_without_asr_result": sum(pid not in asr for pid in in_scope),
        "missing_from_posts_file": len(sheet) - len(posts),
        "errors": errors,
    }, ensure_ascii=False, indent=2))
    return 1 if errors else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name, func in (("asr", cmd_asr), ("claims", cmd_claims)):
        p = sub.add_parser(name)
        p.set_defaults(func=func)
        p.add_argument("--sheet", required=True, type=Path, help="CSV tải từ tab gold_1000_annotation")
        p.add_argument("--posts", required=True, type=Path, help="JSONL bài viết đầy đủ (post_id, post_text, ocr_text, media)")
        p.add_argument("--asr-jsonl", required=True, type=Path)
        p.add_argument("--limit", type=int, default=None, help="Chỉ xử lý N bài chưa làm (chạy thử)")
        if name == "asr":
            p.add_argument("--whisper-model-dir", required=True)
            p.add_argument("--whisper-device", default="cuda")
            p.add_argument("--whisper-compute-type", default="float16")
            p.add_argument("--media-base-dir", type=Path, default=None, help="Gốc của media_path; bỏ trống thì tải từ MinIO")
        else:
            p.add_argument("--out-csv", required=True, type=Path)
            p.add_argument("--dictionary", type=Path, default=REPO_ROOT / "streaming/dictionaries/dictionary-v1.json")
            p.add_argument("--max-new", type=int, default=5, help="Số claim mới tối đa mỗi bài")
            p.add_argument("--rule-only", action="store_true", help="Không gọi vLLM (sẽ không có claim từ ASR)")
            p.add_argument("--vllm-base-url", default="http://127.0.0.1:8000/v1")
            p.add_argument("--vllm-model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
            p.add_argument("--vllm-api-key", default="EMPTY")
            p.add_argument("--vllm-timeout", type=float, default=120.0)
            p.add_argument("--workers", type=int, default=8, help="Số bài gửi vLLM cùng lúc")
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
