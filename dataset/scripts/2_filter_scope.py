"""Task 2.5: lọc bài ngoài phạm vi (TPBVSK, dược mỹ phẩm, sữa dinh dưỡng, thuốc, thiết bị y tế).

Không sửa file gốc: bài giữ lại ghi ra *.scoped.jsonl, bài bị loại ghi ra *.rejected.jsonl kèm
trường reject_reason để kiểm tra / cứu lại bằng mắt.

Chạy từ thư mục data_claw/ (kết quả ghi vào data/processed/):
    python scripts/2_filter_scope.py data/raw/posts.jsonl
    python scripts/2_filter_scope.py data/raw/posts.jsonl --sample 30   # in mẫu bài bị loại vì "ngoài từ vựng"

Bố cục: data/media/ (media), data/raw/ (bản crawl gốc), data/processed/ (kết quả các bước 2–4).
"""
import argparse
import collections
import json
import random
import re
from pathlib import Path

if __package__ == "dataset.scripts":
    from crawler.crawl_posts import CATEGORY_KEYWORDS, guess_category, normalize_text
else:
    from crawl_posts import CATEGORY_KEYWORDS, guess_category, normalize_text

# Từ khóa phạm vi bổ sung cho các nhóm guess_category chưa có (chỉ dùng khi nhóm cũ ra "khac").
EXTRA = {
    "cham_soc_da": ["serum", "kem dưỡng", "kem chống nắng", "chống nắng", "sữa rửa mặt", "mặt nạ", "tinh chất",
                    "trị mụn", "mụn", "thâm", "sạm", "peel", "tái tạo da", "dưỡng da", "dưỡng trắng", "tắm trắng",
                    "retinol", "niacinamide", "vitamin c", "dầu gội", "mọc tóc", "dược mỹ phẩm", "mỹ phẩm"],
    "thuc_pham_chuc_nang": ["thực phẩm chức năng", "tpcn", "tpbvsk", "thực phẩm bảo vệ sức khỏe", "viên uống",
                            "nmn", "omega", "d3k2", "probiotic", "men vi sinh", "thảo dược", "đông y", "yến sào",
                            "nhân sâm", "hồng sâm", "cao hồng", "trà thảo mộc", "bổ sung", "dinh dưỡng", "kha tử"],
    "sua_dinh_duong": ["sữa bột", "sữa công thức", "sữa non", "sữa dinh dưỡng", "sữa tăng cân", "whey"],
    "thuoc": ["thuốc", "điều trị", "chữa", "trị bệnh", "kháng sinh", "đặc trị"],
    "suc_khoe_chung": ["sức khỏe", "sức khoẻ", "hỗ trợ", "công bố", "kiểm nghiệm", "dược", "bệnh", "tiểu đêm", "tiểu bọt",
                       "thận", "u xơ", "u nang", "u tuyến", "tưa lưỡi", "viêm", "sẹo", "tàn nhang", "nám", "tăng đề kháng",
                       "hoạt chất", "chiết xuất", "bác sĩ", "bs tư vấn", "phục hồi", "khớp", "răng miệng", "hôi miệng",
                       "viên đặt", "se khít", "bộ y tế", "cấp phép", "kẽm", "whey", "b12", "chăm sóc da", "skincare", "skin",
                       "da sáng", "nụ vối", "uống", "giảm cân", "đào thải", "bổ", "tâm sinh lý"],
    "thiet_bi_y_te": ["máy đo huyết áp", "máy massage", "đai lưng", "nẹp", "máy xông", "khẩu trang y tế", "máy đo đường huyết"],
}
IN_SCOPE_RE = re.compile(
    r"\b(?:" + "|".join(map(re.escape, [k for kws in (*CATEGORY_KEYWORDS.values(), *EXTRA.values()) for k in kws])) + r")\b"
)
CJK_RE = re.compile(r"[㐀-鿿]")
MIN_LEN = 30  # dưới ngưỡng này không đủ ngữ cảnh để gán nhãn


def reject_reason(r):
    text = (r.get("post_text") or "").strip()
    if not text:
        return "rong_can_ocr" if r.get("media_path") else "rong_khong_media"
    if "{{" in text:
        return "mau_quang_cao_hong"
    letters = [c for c in text if c.isalpha()]
    if letters and len(CJK_RE.findall(text)) / len(letters) > 0.2:
        return "tieng_trung"
    if len(text) < MIN_LEN:
        return "qua_ngan"
    if not IN_SCOPE_RE.search(normalize_text(text)):
        return "ngoai_tu_vung_pham_vi"
    return None


def category(text):
    cat = guess_category(text)
    if cat != "khac":
        return cat
    t = normalize_text(text)
    return next((c for c, kws in EXTRA.items() if any(re.search(r"\b" + re.escape(k) + r"\b", t) for k in kws)), "khac")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--sample", type=int, default=0, help="in N bài ngẫu nhiên bị loại vì ngoài từ vựng")
    a = ap.parse_args()
    src = Path(a.jsonl)
    out_dir = src.parent.parent / "processed" if src.parent.name == "raw" else src.parent
    out_dir.mkdir(exist_ok=True)
    kept, rejected = [], []
    for line in src.read_text(encoding="utf-8-sig").splitlines():
        r = json.loads(line)
        why = reject_reason(r)
        if why:
            rejected.append({**r, "reject_reason": why})
        else:
            r["product_category"] = category(r["post_text"])
            kept.append(r)

    for name, rows in (("scoped", kept), ("rejected", rejected)):
        out = out_dir / f"{src.stem}.{name}.jsonl"
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"{out}: {len(rows)} dòng")
    print("lý do loại:", dict(collections.Counter(r["reject_reason"] for r in rejected)))
    print("nhóm sau lọc:", dict(collections.Counter(r["product_category"] for r in kept).most_common()))
    pool = [r for r in rejected if r["reject_reason"] == "ngoai_tu_vung_pham_vi"]
    for r in random.Random(0).sample(pool, min(a.sample, len(pool))):
        print("-", r["post_text"][:140].replace("\n", " "))


if __name__ == "__main__":
    main()
