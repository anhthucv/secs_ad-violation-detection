"""T15: tách văn bản luật (HTML lưu từ thuvienphapluat / vanban.chinhphu.vn) thành chunk theo Điều/Khoản/Điểm.

Mỗi chunk là một khoản; khoản dài có nhiều điểm được tách theo điểm, kèm câu dẫn của khoản. Trường `text`
giữ nguyên văn để Guardrail (S6) kiểm đoạn trích là chuỗi con; `index_text` đã chuẩn hóa để nhúng và tìm kiếm.

Chạy từ thư mục gốc repo:
    python -m ai.rag.law_chunks ../luat --out ai/rag/data/law_chunks.jsonl
"""
import argparse
import html
import json
import re
import sys
import unicodedata
from pathlib import Path

# Chỉ lấy các điều dùng để kết luận một claim; các văn bản thủ tục, xử phạt y tế, nhãn hàng hóa để ngoài kho.
# skip: khoản/điểm ngoài miền TPBVSK & mỹ phẩm hoặc không đánh giá được từ nội dung bài đăng (thủ tục hồ sơ,
# nghĩa vụ nền tảng, quảng cáo ngoài trời). scope: khóa "điều", "điều:khoản" hoặc "điều:khoản:điểm".
DOCS = (
    {"glob": "Văn bản hợp nhất 88*.html", "doc_id": "luat-qc", "kind": "luat", "effective_from": "2026-01-01",
     "so_hieu": "Luật Quảng cáo 16/2012/QH13 sửa đổi bởi Luật 75/2025/QH15 (VBHN 88/VBHN-VPQH)",
     "articles": ("7", "8", "15a", "19", "20", "23"), "merge": ("7",),
     "skip": ("8:2", "8:4", "8:5", "8:15", "8:16", "20:3", "20:5",
              "20:4:a", "20:4:c", "20:4:đ", "20:4:e", "20:4:g", "20:4:h", "20:4:i"),
     "scope": {"20:4:b": "my_pham", "20:4:d": "thuc_pham"}},
    {"glob": "Nghị định 342*.html", "doc_id": "nd-342-2025", "kind": "nghi_dinh", "effective_from": "2026-02-15",
     "so_hieu": "Nghị định 342/2025/NĐ-CP", "articles": ("3", "4", "5"),
     "scope": {"4": "my_pham", "5": "thuc_pham"}, "merge": ("3",)},  # Điều 3 là danh mục, khoản chỉ vài chữ
    {"glob": "Nghị định 15_2018*.html", "doc_id": "nd-15-2018", "kind": "nghi_dinh", "effective_from": "2018-02-02",
     "so_hieu": "Nghị định 15/2018/NĐ-CP", "articles": ("3", "26", "27"), "skip": ("27:4", "27:5"),
     "clauses": {"3": ("1",)},  # định nghĩa TPBVSK: "giảm nguy cơ mắc bệnh" là công dụng hợp lệ
     "scope": {"3": "thuc_pham", "26": "thuc_pham", "27": "thuc_pham"}},
    {"glob": "Nghị định 87_2026*.html", "doc_id": "nd-87-2026", "kind": "xu_phat", "effective_from": "2026-05-15",
     "so_hieu": "Nghị định 87/2026/NĐ-CP", "articles": ("6", "50", "51", "53", "56", "68", "69", "70", "71"),
     # Điều 69 về quảng cáo thuốc, riêng 69:4:a phạt sản phẩm không phải thuốc quảng cáo như thuốc
     "clauses": {"69": ("4",)}, "skip": ("50:1", "56:1", "69:4:b", "69:4:c", "69:4:d", "69:4:đ", "69:4:e"),
     "scope": {"50:6": "thuc_pham", "70": "my_pham", "71": "thuc_pham"}},
    {"glob": "Thông tư số 06_2011*.html", "doc_id": "tt-06-2011-byt", "kind": "thong_tu", "effective_from": "2011-04-01",
     "so_hieu": "Thông tư 06/2011/TT-BYT", "articles": ("2",), "scope": {"2": "my_pham"},
     "clauses": {"2": ("1",)}},  # chỉ định nghĩa "sản phẩm mỹ phẩm"
    {"glob": "Văn bản hợp nhất 39*.html", "doc_id": "luat-duoc", "kind": "luat", "effective_from": "2017-01-01",
     "so_hieu": "Luật Dược 105/2016/QH13 (VBHN 39/VBHN-VPQH)", "articles": ("6",), "clauses": {"6": ("15",)},
     "scope": {}},  # cấm quảng cáo sản phẩm không phải thuốc có nội dung phòng bệnh, chữa bệnh
)

ARTICLE = re.compile(r"^Điều (\d+[a-z]?)\.\s*(.*)$")
CLAUSE = re.compile(r"^(\d+)\.\s+(.*)$")
POINT = re.compile(r"^([a-zđ])\)\s+(.*)$")
FOOTNOTE = re.compile(r"\[(\d+)\]\s*")
END = re.compile(r"^(Nơi nhận|XÁC THỰC VĂN BẢN HỢP NHẤT)")
REPEALED = re.compile(r"^\(?(được |đã được )?bãi bỏ\)?\.?$", re.IGNORECASE)
DELEGATION = re.compile(r"^(Chính phủ|Bộ trưởng)[^.]{0,80}quy định chi tiết[^.]*\.$")
SPLIT_POINTS_ABOVE = 1200  # ký tự; khoản dài hơn thì tách theo điểm

# Văn bản luật viết kiểu cũ (bác sỹ, sức khoẻ), bài quảng cáo thường viết kiểu mới; đưa về một dạng khi tìm kiếm.
# Chỉ đổi khi oa/oe/uy đứng cuối âm tiết (hoạt, khoản giữ nguyên) và không sau q (quý là đúng).
OLD_STYLE = {"sỹ": "sĩ", "Sỹ": "Sĩ", "SỸ": "SĨ", "oà": "òa", "oá": "óa", "oả": "ỏa", "oã": "õa", "oạ": "ọa",
             "oè": "òe", "oé": "óe", "oẻ": "ỏe", "oẽ": "õe", "oẹ": "ọe", "uỳ": "ùy", "uý": "úy", "uỷ": "ủy",
             "uỹ": "ũy", "uỵ": "ụy"}
OLD_STYLE_RE = re.compile(rf"(?<![qQ])({'|'.join(OLD_STYLE)})(?!\w)")


def index_text(text):
    """Chuẩn hóa dùng chung cho chunk luật và câu truy vấn."""
    return OLD_STYLE_RE.sub(lambda m: OLD_STYLE[m.group(0)], unicodedata.normalize("NFC", text))


def html_lines(raw):
    """Các đoạn văn của phần tiếng Việt; trang thuvienphapluat có thêm bản tiếng Anh trong khối content1 thứ hai."""
    starts = [m.start() for m in re.finditer(r'<div class="content1">', raw)]
    body = raw[starts[0]:starts[1]] if len(starts) > 1 else raw
    body = re.sub(r"(?is)<(script|style).*?</\1>", "", body)
    body = re.sub(r"\s+", " ", body)
    body = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</tr>|</h\d>", "\n", body)
    text = html.unescape(re.sub(r"<[^>]+>", "", body)).replace("\xa0", " ")
    return [re.sub(r"\s+", " ", line).strip() for line in text.split("\n") if line.strip()]


def parse(lines):
    """Trả về (danh sách điều, chú thích). Mỗi điều: {dieu, title, lead, clauses:[{khoan, lead, points:[...]}]}."""
    articles, notes, current = [], {}, None
    lines = iter(lines)
    for line in lines:
        if END.match(line):
            break
        marks = FOOTNOTE.findall(line)
        # VBHN viết "3.[15] Quảng cáo...": thay chú thích bằng khoảng trắng để "3." vẫn khớp CLAUSE.
        clean = re.sub(r"\s+", " ", FOOTNOTE.sub(" ", line)).strip()
        if match := ARTICLE.match(clean):
            current = {"dieu": match.group(1), "title": match.group(2), "lead": [], "clauses": [], "marks": marks}
            articles.append(current)
        elif current is None or clean.startswith(("Chương ", "Mục ")) or clean.isupper():
            continue
        elif match := CLAUSE.match(clean):
            current["clauses"].append({"khoan": match.group(1), "lead": [match.group(2)], "points": [], "marks": marks})
        elif (match := POINT.match(clean)) and current["clauses"]:
            current["clauses"][-1]["points"].append({"diem": match.group(1), "text": match.group(2), "marks": marks})
        elif current["clauses"] and current["clauses"][-1]["points"]:
            current["clauses"][-1]["points"][-1]["text"] += " " + clean
            current["clauses"][-1]["points"][-1]["marks"] += marks
        elif current["clauses"]:
            current["clauses"][-1]["lead"].append(clean)
            current["clauses"][-1]["marks"] += marks
        else:
            current["lead"].append(clean)
            current["marks"] += marks
    for line in lines:  # chú thích sửa đổi của văn bản hợp nhất nằm sau phần xác thực
        if match := re.match(r"^\[(\d+)\]\s*(.*)$", line):
            notes[match.group(1)] = match.group(2)
    return articles, notes


def chunks(doc, articles, notes):
    wanted = {a["dieu"]: a for a in articles if a["dieu"] in doc["articles"]}
    missing = set(doc["articles"]) - wanted.keys()
    if missing:
        raise ValueError(f"{doc['doc_id']}: không tìm thấy Điều {sorted(missing)}")
    for dieu in doc["articles"]:
        article = wanted[dieu]
        clauses = [c for c in article["clauses"] if c["khoan"] in doc.get("clauses", {}).get(dieu, (c["khoan"],))]
        if dieu in doc.get("merge", ()):
            clauses = [{"khoan": None, "points": [], "marks": [m for c in clauses for m in c["marks"]],
                        "lead": ["\n".join(f"{c['khoan']}. {' '.join(c['lead'])}" for c in clauses)]}]
        units = []
        for clause in clauses or [{"khoan": None, "lead": article["lead"], "points": [], "marks": []}]:
            lead = " ".join(clause["lead"])
            if (REPEALED.match(lead) or DELEGATION.match(lead)) and not clause["points"]:
                continue
            body = "\n".join([lead] + [f"{p['diem']}) {p['text']}" for p in clause["points"]])
            marks = clause["marks"] + [m for p in clause["points"] for m in p["marks"]]
            if len(body) <= SPLIT_POINTS_ABOVE or not clause["points"]:
                units.append((clause["khoan"], None, body, marks))
            else:
                units += [(clause["khoan"], p["diem"], f"{lead}\n{p['diem']}) {p['text']}", clause["marks"] + p["marks"])
                          for p in clause["points"] if not REPEALED.match(p["text"])]
        skip = set(doc.get("skip", ()))
        for khoan, diem, body, marks in units:
            keys = (f"{dieu}:{khoan}:{diem}", f"{dieu}:{khoan}", dieu)
            if keys[0] in skip or keys[1] in skip:
                continue
            scope = next((doc["scope"][k] for k in keys if k in doc["scope"]), "chung")
            amended = sorted({"75/2025/QH15" for m in marks + article["marks"] if "75/2025/QH15" in notes.get(m, "")})
            where = f"Điều {dieu}" + (f" khoản {khoan}" if khoan else "") + (f" điểm {diem}" if diem else "")
            header = f"{doc['so_hieu']}, {where}. {article['title']}"
            yield {
                "chunk_id": ":".join([doc["doc_id"], f"d{dieu}"] + ([f"k{khoan}"] if khoan else []) + ([diem] if diem else [])),
                "doc_id": doc["doc_id"], "so_hieu": doc["so_hieu"], "kind": doc["kind"],
                "dieu": dieu, "dieu_title": article["title"], "khoan": khoan, "diem": diem,
                "product_scope": scope, "effective_from": doc["effective_from"],
                "amended_by": amended, "citation": where, "text": body,
                "index_text": index_text(f"{header}\n{body}"),
            }


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", type=Path, help="thư mục chứa các file HTML văn bản luật")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    rows = []
    for doc in DOCS:
        files = sorted(args.src.glob(doc["glob"]))
        if len(files) != 1:
            raise SystemExit(f"{doc['doc_id']}: cần đúng 1 file khớp {doc['glob']!r}, thấy {len(files)}")
        articles, notes = parse(html_lines(files[0].read_text(encoding="utf-8", errors="replace")))
        found = list(chunks(doc, articles, notes))
        print(f"{doc['doc_id']}: {len(articles)} điều, lấy {len(doc['articles'])} điều -> {len(found)} chunk")
        rows += found
    if len({r["chunk_id"] for r in rows}) != len(rows):
        raise SystemExit("chunk_id bị trùng")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as out:
        out.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    print(f"{len(rows)} chunk -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
