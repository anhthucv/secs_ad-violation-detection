"""Sample 900 new stratified posts (630 FB + 270 Tiki), extract atomic claims,
merge with the 100 labeled pilot posts into a 1,000-post dataset (700 FB / 300 Tiki),
and package all CSVs, JSONLs, IDs, summary, and annotation docs into a ZIP for Google Drive.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.stage3.claim_decomposer import (  # noqa: E402
    _is_garbled_ocr_clause,
    decompose_claims,
    run_batch,
)
from dataset.scripts.sample_pilot_100 import (  # noqa: E402
    _apportion_strata,
    _media_uri,
    _pick_from_stratum,
)
from streaming.dictionary import file_payload, parse_snapshot  # noqa: E402
from streaming.normalization import normalize  # noqa: E402
from streaming.phrases import match_phrases  # noqa: E402

ANNOTATION_COLUMNS = [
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
]

CLAIMS_ONLY_COLUMNS = [c for c in ANNOTATION_COLUMNS if c not in ("post_text_preview", "ocr_text_preview")]

README_TEMPLATE = """# Hướng dẫn gán nhãn & double-check bộ dữ liệu 1,000 bài (Gold 1000)

Bộ dữ liệu gồm **1,000 bài** ({n_fb_total} Facebook Ads + {n_tiki_total} Tiki, tỉ lệ 70/30), được ghép từ:
- **100 bài pilot cũ** (`sample_no` `1..{old_pilot_posts}` — **{old_pilot_claims} claims**): đã có nhãn sơ bộ, `review_status = pending_review`.
- **900 bài mới** (`sample_no` `{new_start}..{total_posts}` — **{new_claims} claims**): chưa gán nhãn, `review_status = unreviewed`.
- **Tổng cộng**: **{total_claims} claims** trên **{total_posts} bài**.

## 1. Danh sách file trong gói `gold_1000/`

| File | Mục đích |
|---|---|
| `gold_1000_claims_only.csv` | **File chính gọn nhẹ để import Google Sheets** (17 cột, bỏ 2 cột preview dài) — gán nhãn nhanh toàn bộ 1,000 bài. |
| `gold_1000_annotation.csv` | Bản đầy đủ 19 cột (có thêm `post_text_preview`, `ocr_text_preview`) để tra cứu ngữ cảnh khi câu claim chưa rõ. |
| `new_900_claims_only.csv` | Chỉ riêng {new_claims} claims của **900 bài mới** (17 cột), tiện chia batch cho các thành viên. |
| `new_900_annotation.csv` | Chỉ riêng {new_claims} claims của **900 bài mới** (19 cột, có preview ngữ cảnh). |
| `gold_1000_posts.jsonl` | Dữ liệu gốc đầy đủ của 1,000 bài (`post_text`, `ocr_text`, metadata). |
| `gold_1000_claims.jsonl` | Kết quả tách claim atomic dạng JSONL của 1,000 bài. |
| `new_900_posts.jsonl` | Dữ liệu gốc của riêng 900 bài mới. |
| `new_900_claims.jsonl` | Kết quả tách claim JSONL của riêng 900 bài mới. |
| `gold_1000_ids.json` | Danh sách `post_id` của toàn bộ 1,000 bài (dùng để đóng băng, tránh rò rỉ sang tập train/silver khác). |
| `new_900_ids.json` | Danh sách `post_id` của 900 bài mới. |
| `gold_1000_summary.json` | Thống kê phân bố nền tảng, danh mục, loại claim, số lượng nhãn cũ và `review_status`. |
| `guideline.md` | Hướng dẫn gán nhãn gốc của nhóm (T10). |

> Cả 4 file CSV đều mã hóa **UTF-8 with BOM (`utf-8-sig`)** — mở trực tiếp bằng Excel hoặc import vào Google Sheets đều hiển thị đúng tiếng Việt.

## 2. Quy trình cho thành viên nhóm

### A. Double-check 100 bài cũ (`sample_no` `1..{old_pilot_posts}`, `review_status = pending_review`)
1. Lọc `review_status = pending_review` ({old_pilot_claims} claims).
2. Kiểm tra `label`, `regulation_reference`, `annotation_reason`.
3. Nếu đúng: giữ nguyên, điền tên vào cột `annotator`, đổi `review_status` → `approved`.
4. Nếu cần sửa: chỉnh trực tiếp `label`/`regulation_reference`/`annotation_reason`, điền `annotator`, đổi `review_status` → `approved`.

### B. Gán nhãn 900 bài mới (`sample_no` `{new_start}..{total_posts}`, `review_status = unreviewed`)
1. Lọc `review_status = unreviewed` ({new_claims} claims) — hoặc mở trực tiếp `new_900_claims_only.csv` / `new_900_annotation.csv`.
2. Điền đầy đủ 4 cột: `label`, `regulation_reference`, `annotation_reason`, `annotator`.
3. Đổi `review_status` → `reviewed` (sau khi người thứ 2 kiểm tra chéo thì đổi thành `approved`).

## 3. Bộ 6 nhãn hợp lệ (`label`)

Chỉ dùng đúng 1 trong 6 giá trị chuẩn sau (trùng khớp với `pilot_100_annotation_labeled.csv`):

1. `COMPLIANT` — Tuyên bố tuân thủ quy định (mô tả hỗ trợ/bổ sung hợp lệ, câu khuyến cáo bắt buộc "không phải là thuốc...", thông tin tuyển dụng/bán hàng trung tính).
2. `PROHIBITED_MEDICAL_CLAIM` — Nói như thuốc, hứa điều trị/chữa khỏi bệnh cho TPBVSK/mỹ phẩm ("đặc trị", "trị dứt điểm", "không tái phát", "ngừa ung thư").
3. `EXAGGERATED_ABSOLUTE_CLAIM` — Phóng đại, tuyệt đối hóa hoặc cam kết hiệu quả không chứng minh ("100%", "số 1", "tốt nhất", "hết sạch sau 7 ngày", "không tác dụng phụ").
4. `MISLEADING_AUTHORITY_ENDORSEMENT` — Mượn uy tín bác sĩ, chuyên gia, viện nghiên cứu, cơ quan nhà nước ("bác sĩ khuyên dùng", "Bộ Y tế khuyên", "đạt chuẩn FDA" không kèm căn cứ kiểm chứng).
5. `METADATA_MISMATCH_OR_UNVERIFIED_REG` — Sai/thiếu hồ sơ công bố, số ĐKSP/CBSP/XNQC hoặc thiếu câu khuyến cáo bắt buộc theo quy định.
6. `NEI` — Not Enough Information (claim mơ hồ, OCR vỡ chữ không đọc được, hoặc cần mở media/hồ sơ gốc mới kết luận được).

> Lưu ý: Có **{new_garbled_ocr_claims_count}** claim nguồn OCR trong 900 bài mới bị cảnh báo nhiễu ký tự — nếu không đọc được nghĩa rõ ràng thì gán `NEI` và ghi chú ngắn trong `annotation_reason`.
"""


def _load_eligible_excluding(
    path: Path,
    snapshot: Any,
    *,
    stratum_field: str,
    exclude_ids: set[str],
    min_text_chars: int = 40,
    require_claims: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Input JSONL not found: {path}")
    strata: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[str] = set()

    with path.open("r", encoding="utf-8-sig") as fin:
        for line in fin:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            pid = row.get("post_id")
            if not isinstance(pid, str) or not pid.strip():
                continue
            if pid in exclude_ids or pid in seen:
                continue
            seen.add(pid)

            post_text = (row.get("post_text") or "").strip()
            ocr_text = (row.get("ocr_text") or "").strip()
            if len(post_text) < min_text_chars:
                continue

            if require_claims and not decompose_claims(
                post_text, ocr_text, snapshot=snapshot, backend="rule", max_claims=1
            ):
                continue

            combined = normalize("\n".join(p for p in (post_text, ocr_text) if p), snapshot.replacements)
            try:
                matches = match_phrases(combined, snapshot.phrases)
            except ValueError:
                matches = []
            phrase_ids = sorted({m["phrase_id"] for m in matches})

            row_copy = dict(row)
            row_copy["_matched_phrase_ids"] = phrase_ids
            row_copy["_has_ocr"] = bool(ocr_text)
            key = str(row.get(stratum_field) or "khac")
            strata[key].append(row_copy)

    return dict(strata)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as fin:
        for line in fin:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fout:
        for row in rows:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_csv(path: Path) -> tuple[list[str], list[list[str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fin:
        reader = csv.reader(fin)
        header = next(reader)
        rows = list(reader)
    return header, rows


def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerow(header)
        writer.writerows(rows)


def _strip_preview_cols(header: list[str], rows: list[list[str]]) -> tuple[list[str], list[list[str]]]:
    keep_idx = [i for i, col in enumerate(header) if col not in ("post_text_preview", "ocr_text_preview")]
    new_header = [header[i] for i in keep_idx]
    new_rows = [[row[i] for i in keep_idx] for row in rows]
    return new_header, new_rows


def _count_garbled_ocr_claims(claims_records: list[dict[str, Any]]) -> int:
    count = 0
    for rec in claims_records:
        for cl in rec.get("claims") or []:
            if cl.get("claim_source") == "ocr_text" and _is_garbled_ocr_clause(str(cl.get("claim_text") or "")):
                count += 1
    return count


def build_gold_1000(
    *,
    fb_path: Path,
    tiki_path: Path,
    pilot_dir: Path,
    dictionary_path: Path,
    guideline_path: Path,
    out_dir: Path,
    zip_out: Path,
    n_fb_new: int = 630,
    n_tiki_new: int = 270,
    seed: int = 2026,
    max_claims: int = 8,
    min_text_chars: int = 40,
) -> dict[str, Any]:
    snapshot = parse_snapshot(file_payload(dictionary_path))
    rng = random.Random(seed)

    pilot_ids_path = pilot_dir / "pilot_100_ids.json"
    pilot_posts_path = pilot_dir / "pilot_100_posts.jsonl"
    pilot_claims_path = pilot_dir / "pilot_100_claims.jsonl"
    pilot_ann_csv_path = pilot_dir / "pilot_100_annotation_labeled.csv"
    pilot_claims_csv_path = pilot_dir / "pilot_100_claims_labeled.csv"

    pilot_ids_list = json.loads(pilot_ids_path.read_text(encoding="utf-8-sig"))
    pilot_ids = set(pilot_ids_list)
    old_posts = _read_jsonl(pilot_posts_path)
    old_claims = _read_jsonl(pilot_claims_path)
    start_sample_no = len(old_posts)

    # 1. Sample 900 new stratified posts disjoint from pilot_100
    fb_strata = _load_eligible_excluding(
        fb_path,
        snapshot,
        stratum_field="product_category",
        exclude_ids=pilot_ids,
        min_text_chars=min_text_chars,
        require_claims=True,
    )
    tiki_strata = _load_eligible_excluding(
        tiki_path,
        snapshot,
        stratum_field="domain",
        exclude_ids=pilot_ids,
        min_text_chars=min_text_chars,
        require_claims=True,
    )

    fb_avail = sum(len(v) for v in fb_strata.values())
    tiki_avail = sum(len(v) for v in tiki_strata.values())
    if fb_avail < n_fb_new:
        raise ValueError(f"Not enough eligible non-pilot FB posts: need {n_fb_new}, found {fb_avail}")
    if tiki_avail < n_tiki_new:
        raise ValueError(f"Not enough eligible non-pilot Tiki posts: need {n_tiki_new}, found {tiki_avail}")

    fb_alloc = _apportion_strata(fb_strata, n_fb_new)
    tiki_alloc = _apportion_strata(tiki_strata, n_tiki_new)

    selected: list[dict[str, Any]] = []
    for cat in sorted(fb_alloc):
        selected.extend(_pick_from_stratum(fb_strata[cat], fb_alloc[cat], rng, signal_ratio=0.65))
    for dom in sorted(tiki_alloc):
        selected.extend(_pick_from_stratum(tiki_strata[dom], tiki_alloc[dom], rng, signal_ratio=0.65))

    rng.shuffle(selected)
    expected_new = n_fb_new + n_tiki_new
    if len(selected) != expected_new:
        raise AssertionError(f"Expected {expected_new} new posts, got {len(selected)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    new_posts_path = out_dir / "new_900_posts.jsonl"
    new_ids_path = out_dir / "new_900_ids.json"
    new_claims_path = out_dir / "new_900_claims.jsonl"
    new_ann_csv_path = out_dir / "new_900_annotation.csv"
    new_claims_only_csv_path = out_dir / "new_900_claims_only.csv"

    new_posts_clean: list[dict[str, Any]] = []
    for idx, row in enumerate(selected, start=1):
        phrase_ids = row.pop("_matched_phrase_ids", [])
        row.pop("_has_ocr", None)
        row["pilot_sample_no"] = start_sample_no + idx
        row["media_uri"] = _media_uri(row.get("media_path"))
        row["matched_phrase_ids"] = phrase_ids
        new_posts_clean.append(row)

    _write_jsonl(new_posts_path, new_posts_clean)
    new_ids_list = sorted(r["post_id"] for r in new_posts_clean)
    new_ids_path.write_text(json.dumps(new_ids_list, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 2. Extract atomic claims on the 900 new posts
    new_claim_stats = run_batch(
        input_jsonl=new_posts_path,
        out_jsonl=new_claims_path,
        out_csv=new_ann_csv_path,
        dictionary_path=dictionary_path,
        backend="rule",
        max_claims=max_claims,
    )

    new_claims_records = _read_jsonl(new_claims_path)
    zero_claim_posts = [r["post_id"] for r in new_claims_records if int(r.get("claim_count") or 0) < 1]
    if zero_claim_posts:
        raise AssertionError(f"Found {len(zero_claim_posts)} new posts with 0 claims: {zero_claim_posts[:5]}")

    new_ann_header, new_ann_rows = _read_csv(new_ann_csv_path)
    if new_ann_header != ANNOTATION_COLUMNS:
        raise AssertionError(f"Unexpected new annotation header: {new_ann_header}")
    new_co_header, new_co_rows = _strip_preview_cols(new_ann_header, new_ann_rows)
    if new_co_header != CLAIMS_ONLY_COLUMNS:
        raise AssertionError(f"Unexpected new claims-only header: {new_co_header}")
    _write_csv(new_claims_only_csv_path, new_co_header, new_co_rows)

    # 3. Merge old labeled pilot (1..N) + new (N+1..N+M)
    old_id_set = set(pilot_ids_list)
    new_id_set = set(new_ids_list)
    overlap = old_id_set & new_id_set
    if overlap:
        raise AssertionError(f"Pilot/new ID overlap detected: {len(overlap)} ids")

    merged_posts = old_posts + new_posts_clean
    merged_claims = old_claims + new_claims_records
    merged_ids = sorted(old_id_set | new_id_set)

    expected_total_posts = len(old_posts) + len(new_posts_clean)
    if len(merged_posts) != expected_total_posts or len({r["post_id"] for r in merged_posts}) != expected_total_posts:
        raise AssertionError("Merged posts count or uniqueness check failed.")
    if len(merged_claims) != expected_total_posts or len({r["post_id"] for r in merged_claims}) != expected_total_posts:
        raise AssertionError("Merged claims count or uniqueness check failed.")
    if len(merged_ids) != expected_total_posts:
        raise AssertionError("Merged IDs count check failed.")

    _write_jsonl(out_dir / "gold_1000_posts.jsonl", merged_posts)
    _write_jsonl(out_dir / "gold_1000_claims.jsonl", merged_claims)
    (out_dir / "gold_1000_ids.json").write_text(
        json.dumps(merged_ids, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    old_ann_header, old_ann_rows = _read_csv(pilot_ann_csv_path)
    if old_ann_header != new_ann_header:
        raise AssertionError(f"Annotation CSV header mismatch:\n  old={old_ann_header}\n  new={new_ann_header}")
    merged_ann_rows = old_ann_rows + new_ann_rows
    _write_csv(out_dir / "gold_1000_annotation.csv", old_ann_header, merged_ann_rows)

    old_co_header, old_co_rows = _read_csv(pilot_claims_csv_path)
    if old_co_header != new_co_header:
        raise AssertionError(f"Claims-only CSV header mismatch:\n  old={old_co_header}\n  new={new_co_header}")
    merged_co_rows = old_co_rows + new_co_rows
    _write_csv(out_dir / "gold_1000_claims_only.csv", old_co_header, merged_co_rows)

    # 4. Compute summary stats
    by_source_group: Counter[str] = Counter()
    by_category: Counter[str] = Counter()
    by_domain: Counter[str] = Counter()
    with_signal = 0
    with_ocr = 0
    for row in merged_posts:
        plat = str(row.get("platform") or "unknown")
        by_source_group["tiki" if plat == "tiki" else "facebook"] += 1
        by_category[str(row.get("product_category") or "khac")] += 1
        if row.get("domain"):
            by_domain[str(row["domain"])] += 1
        if row.get("matched_phrase_ids"):
            with_signal += 1
        if (row.get("ocr_text") or "").strip():
            with_ocr += 1

    label_idx = old_ann_header.index("label")
    status_idx = old_ann_header.index("review_status")
    old_label_dist = Counter(r[label_idx] for r in old_ann_rows)
    review_status_dist = Counter(r[status_idx] for r in merged_ann_rows)
    new_garbled_ocr_count = _count_garbled_ocr_claims(new_claims_records)

    summary: dict[str, Any] = {
        "seed": seed,
        "old_pilot_posts": len(old_posts),
        "new_posts": len(new_posts_clean),
        "total_posts": len(merged_posts),
        "by_source_group": dict(sorted(by_source_group.items())),
        "by_product_category": dict(sorted(by_category.items())),
        "by_tiki_domain": dict(sorted(by_domain.items())),
        "with_phrase_signal": with_signal,
        "without_phrase_signal": len(merged_posts) - with_signal,
        "with_ocr_text": with_ocr,
        "old_pilot_claims": len(old_ann_rows),
        "new_claims": len(new_ann_rows),
        "total_claims": len(merged_ann_rows),
        "new_claims_by_type": new_claim_stats["by_claim_type"],
        "new_claims_by_source": new_claim_stats["by_claim_source"],
        "new_garbled_ocr_claims_count": new_garbled_ocr_count,
        "old_label_distribution": dict(sorted(old_label_dist.items())),
        "review_status_distribution": dict(sorted(review_status_dist.items())),
        "fb_new_allocation": fb_alloc,
        "tiki_new_allocation": tiki_alloc,
    }
    (out_dir / "gold_1000_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # 5. Copy guideline & write README_ANNOTATION.md
    if guideline_path.is_file():
        shutil.copy2(guideline_path, out_dir / "guideline.md")

    readme_text = README_TEMPLATE.format(
        n_fb_total=by_source_group.get("facebook", 0),
        n_tiki_total=by_source_group.get("tiki", 0),
        old_pilot_posts=len(old_posts),
        old_pilot_claims=len(old_ann_rows),
        new_start=len(old_posts) + 1,
        total_posts=len(merged_posts),
        new_claims=len(new_ann_rows),
        total_claims=len(merged_ann_rows),
        new_garbled_ocr_claims_count=new_garbled_ocr_count,
    )
    (out_dir / "README_ANNOTATION.md").write_text(readme_text, encoding="utf-8")

    # 6. Zip everything inside out_dir under gold_1000/<filename>
    zip_out.parent.mkdir(parents=True, exist_ok=True)
    bundle_files = sorted(p for p in out_dir.iterdir() if p.is_file())
    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fpath in bundle_files:
            zf.write(fpath, arcname=f"gold_1000/{fpath.name}")

    summary["zip_path"] = str(zip_out)
    summary["zip_size_bytes"] = zip_out.stat().st_size
    summary["zip_file_count"] = len(bundle_files)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Sample 900 new posts, extract claims, merge with pilot_100 into gold_1000, and create Drive ZIP."
    )
    ap.add_argument("--fb", type=Path, default=Path("data/data_fb/cleaned/fb_cleaned_scoped_dedup.jsonl"))
    ap.add_argument("--tiki", type=Path, default=Path("data/data_tiki/cleaned/tiki_cleaned_dedup.jsonl"))
    ap.add_argument("--pilot-dir", type=Path, default=Path("data/pilot_100"))
    ap.add_argument("--dictionary", type=Path, default=Path("streaming/dictionaries/dictionary-v1.json"))
    ap.add_argument("--guideline", type=Path, default=Path("dataset/guideline.md"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/gold_1000"))
    ap.add_argument("--zip-out", type=Path, default=Path("data/gold_1000_drive_bundle.zip"))
    ap.add_argument("--n-fb-new", type=int, default=630)
    ap.add_argument("--n-tiki-new", type=int, default=270)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-claims", type=int, default=8)
    args = ap.parse_args(argv)

    summary = build_gold_1000(
        fb_path=args.fb,
        tiki_path=args.tiki,
        pilot_dir=args.pilot_dir,
        dictionary_path=args.dictionary,
        guideline_path=args.guideline,
        out_dir=args.out_dir,
        zip_out=args.zip_out,
        n_fb_new=args.n_fb_new,
        n_tiki_new=args.n_tiki_new,
        seed=args.seed,
        max_claims=args.max_claims,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
