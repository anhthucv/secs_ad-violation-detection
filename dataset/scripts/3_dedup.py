"""Task 2.4: khử bài trùng nội dung. Giữ dòng đầu tiên, KHÔNG xóa media.

Khóa trùng = post_text sau khi gộp khoảng trắng và hạ chữ thường. Không dùng normalize_text
(NFKC, bỏ dấu chấm) để các biến thể né kiểm duyệt vẫn là bài riêng, dùng làm bộ kiểm thử S1.

Chạy từ thư mục data_claw/ (ghi cạnh đầu vào: *.dedup.jsonl, *.duplicates.jsonl):
    python scripts/3_dedup.py data/processed/posts.scoped.jsonl
"""
import json
import re
import sys
from pathlib import Path

src = Path(sys.argv[1])
first, kept, dups = {}, [], []
for line in src.read_text(encoding="utf-8-sig").splitlines():
    r = json.loads(line)
    key = re.sub(r"\s+", " ", r["post_text"]).strip().lower()
    if key in first:
        dups.append({**r, "dup_of": first[key]})
    else:
        first[key] = r["post_id"]
        kept.append(r)

for name, rows in (("dedup", kept), ("duplicates", dups)):
    out = src.with_suffix(f".{name}.jsonl")
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{out}: {len(rows)} dòng")

# media của bài trùng giữ nguyên trên đĩa; báo số file không còn dòng nào trỏ tới
used = {r["media_path"] for r in kept if r.get("media_path")}
orphan = {r["media_path"] for r in dups if r.get("media_path")} - used
print(f"media chỉ còn bài trùng trỏ tới (không xóa): {len(orphan)} file")
