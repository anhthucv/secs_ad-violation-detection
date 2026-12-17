"""Kiểm tra bộ dữ liệu crawl có đủ file không (chạy được ở máy local lẫn trên server).

Chạy từ thư mục data_claw/ (base = thư mục chứa data/media/):
  python scripts/1_check_data.py data/raw/posts.jsonl --base .
  python scripts/1_check_data.py data/raw/posts.jsonl --base . --save data/raw/manifest.csv     # xuất manifest
  python scripts/1_check_data.py data/raw/posts.jsonl --base . --compare data/raw/manifest.csv  # so với bản gốc
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("jsonl")
ap.add_argument("--base", default=".", help="thư mục mà media_path được tính tương đối từ đó")
ap.add_argument("--save", help="ghi manifest csv")
ap.add_argument("--compare", help="manifest csv của bản gốc")
a = ap.parse_args()
base = Path(a.base)

rows, bad, ids, dup = [], 0, set(), 0
with open(a.jsonl, encoding="utf-8-sig") as f:
    for i, line in enumerate(f, 1):
        try:
            r = json.loads(line)
        except ValueError:
            bad += 1
            print(f"dòng {i}: JSON lỗi (file có thể bị cắt dở)")
            continue
        if r["post_id"] in ids:
            dup += 1
        ids.add(r["post_id"])
        rows.append(r)

# media_path có thể dùng \ (Windows) hoặc /; chuẩn hóa về /
want = {}
for r in rows:
    p = r.get("media_path")
    if p and p != "None":
        want[p.replace("\\", "/")] = r["post_id"]

missing = [p for p in want if not (base / p).is_file()]
empty = [p for p in want if (base / p).is_file() and (base / p).stat().st_size == 0]
mdir = base / "data" / "media"
on_disk = {p.relative_to(base).as_posix() for p in mdir.rglob("*") if p.is_file()} if mdir.exists() else set()
orphan = on_disk - set(want)

print(f"dòng hợp lệ: {len(rows)} | dòng lỗi: {bad} | post_id trùng: {dup}")
print(f"media được tham chiếu: {len(want)} | thiếu: {len(missing)} | dung lượng 0: {len(empty)}")
print(f"file thừa trong data/media (không dòng nào trỏ tới): {len(orphan)}")
for p in missing[:10]:
    print("  THIẾU:", p)

problems = bool(bad or missing or empty)

if a.save:
    with open(a.save, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "size"])
        w.writerow(["__rows__", len(rows)])
        for p in sorted(want):
            if (base / p).is_file():
                w.writerow([p, (base / p).stat().st_size])
    print("đã ghi manifest:", a.save)

if a.compare:
    ref = {r["path"]: int(r["size"]) for r in csv.DictReader(open(a.compare, encoding="utf-8"))}
    n_ref = ref.pop("__rows__", None)
    if n_ref is not None and n_ref != len(rows):
        print(f"SỐ DÒNG khác bản gốc: gốc {n_ref} / hiện {len(rows)}")
        problems = True
    gone = [p for p in ref if p not in on_disk]
    diff = [p for p in ref if p in on_disk and (base / p).stat().st_size != ref[p]]
    print(f"so với bản gốc: thiếu {len(gone)} | sai dung lượng (upload lỗi/cắt) {len(diff)}")
    for p in (gone + diff)[:10]:
        print("  LỆCH:", p)
    problems = problems or bool(gone or diff)

print("KẾT QUẢ:", "CÓ VẤN ĐỀ" if problems else "ĐỦ")
sys.exit(1 if problems else 0)
