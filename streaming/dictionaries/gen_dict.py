"""Draft dictionary-v1.json + candidate-rule-v1.json from ad_keywords.txt. Usage: gen_dict.py <ad_keywords.txt> <out_dir>"""
import json, re, sys, unicodedata
from pathlib import Path

GROUPS = {  # header in ad_keywords.txt -> id prefix; topic groups are left out on purpose (data was crawled by them)
    "Dấu hiệu rủi ro": "risk", "Mạo danh uy tín": "authority", "Lách luật": "evasion", "Đối chứng tuân thủ": "compliance",
}
SCIENCE_CLAIMS = {"chứng minh lâm sàng", "chuẩn y khoa", "đạt chuẩn FDA", "công nghệ nano"}  # ingredients are NER's job
# Luật Quảng cáo 16/2012/QH13 Đ8 k11 (amended by 75/2025/QH15): superlatives need legal proof documents.
# Bare "tốt nhất"/"duy nhất" mostly flag promos ("ưu đãi tốt nhất", "duy nhất hôm nay"), and "sản phẩm tốt nhất"
# was a shop slogan in the review sample, so keep only health/quality uses.
SUPERLATIVES = ["hiệu quả tốt nhất", "chất lượng tốt nhất", "kết quả tốt nhất", "giải pháp tốt nhất"]
LAW = [  # shortcut: drug-like claims drafted without an exact article, cite one before the report
    # "khỏi bệnh" was dropped: in the review sample it was mostly "mau khỏi bệnh" wishes
    "có tác dụng như thuốc", "trị dứt điểm", "khỏi 100%", "hiệu quả 100%",
    "an toàn 100%", "cam kết khỏi", "hết hẳn", "vĩnh viễn", "thần dược",
]
REVIEW = [  # claims missed by the 30+30 manual review sample (2026-12-17)
    "hiệu quả lâm sàng", "đánh bay", "hết nám", "sạch nám", "không tái phát", "hiệu quả rõ rệt", "trẻ ra",
]
COMPLIANCE_EXTRA = ["không phải là thuốc", "không có tác dụng thay thế thuốc chữa bệnh"]
TEENCODE = {  # only tokens whose meaning was unambiguous in posts.scoped.dedup.anon.jsonl
    "ko": "không", "đc": "được", "dc": "được", "sp": "sản phẩm", "tpcn": "thực phẩm chức năng",
    "bs": "bác sĩ", "ib": "nhắn tin", "inb": "nhắn tin", "lh": "liên hệ", "ctv": "cộng tác viên",
    "hsd": "hạn sử dụng", "ae": "anh em", "mn": "mọi người",
}
RULE_PREFIXES = ("risk", "authority", "evasion", "science")


def plain(text):
    text = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return unicodedata.normalize("NFC", "".join(c for c in text if not unicodedata.combining(c)))


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", plain(text).casefold()).strip("-") or "x"


def entries(path):
    group = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("#"):
            header = line.lstrip("# ")
            group = next((p for h, p in GROUPS.items() if header.startswith(h)), "science" if header.startswith("Science") else None)
        elif line and group and (group != "science" or line in SCIENCE_CLAIMS):
            yield group, line, "ad_keywords"
    yield from (("risk", t, "Luật QC Đ8 k11") for t in SUPERLATIVES)
    yield from (("risk", t, "luat-draft") for t in LAW)
    yield from (("risk", t, "review") for t in REVIEW)
    yield from (("compliance", t, "NĐ 15/2018 Đ27") for t in COMPLIANCE_EXTRA)


phrases, seen = [], set()
for group, text, source in entries(sys.argv[1]):
    for variant, suffix in ((text, ""), (plain(text), ".nodiac")):
        pid = f"{group}.{slug(text)}{suffix}"
        if variant.casefold() in seen or pid in {p["id"] for p in phrases}:
            continue
        seen.add(variant.casefold())
        phrases.append({"id": pid, "text": variant, "group": group, "source": source})

out = Path(sys.argv[2])
(out / "dictionary-v1.json").write_text(json.dumps(
    {"version": "dictionary-v1", "teencode": TEENCODE, "phrases": phrases}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
(out / "candidate-rule-v1.json").write_text(json.dumps(
    {"version": "candidate-rule-v1", "phrase_ids": [p["id"] for p in phrases if p["group"] in RULE_PREFIXES],
     "require_ner": False}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(len(phrases), "phrases")
