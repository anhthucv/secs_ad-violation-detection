"""Task 2.7: che thông tin cá nhân trong post_text (SĐT, email, link Zalo). Không sửa file gốc.

Chạy từ thư mục data_claw/ (ghi *.anon.jsonl, in số lượng + mẫu trước/sau):
    python scripts/4_anonymize.py data/processed/posts.scoped.dedup.jsonl
    python scripts/4_anonymize.py --test        # tự kiểm tra regex

SĐT viết bằng chữ số Unicode lạ (𝟎𝟗𝟖…) vẫn bắt được: so khớp trên bản NFKC từng ký tự, rồi che đúng vị trí ở bản gốc.
shortcut: chỉ che SĐT/email/Zalo; tên người, địa chỉ, CCCD chưa xử lý, nâng cấp nếu cần chia sẻ công khai.
"""
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

# 0xxxxxxxxx / +84xxxxxxxxx; cho phép dấu cách . - giữa các chữ số. Không bắt khi dính chữ số đứng trước.
PHONE = re.compile(r"(?<!\d)(?:\(?\+?\(?84\)?|0)(?:[\s.\-]?\d){9,10}(?!\d)")
# Cách viết mà PHONE bỏ sót: mã vùng trong ngoặc, nhiều dấu cách/chấm/gạch liền nhau. Chỉ nhận đúng độ dài số Việt Nam.
_GAP = r"(?:[^\S\n]|[.\-‐-―_()]){0,5}"
WIDE_PHONE = re.compile(
    r"(?<![\w/=&?%#+])(?<!\d[.,\-])(?:"
    rf"\(?0[35789](?:{_GAP}\d){{8}}"  # di động, 10 số
    rf"|\(?02(?:{_GAP}\d){{9}}"  # cố định, 11 số
    rf"|\(?\+{_GAP}84{_GAP}(?:0{_GAP})?(?:[35789](?:{_GAP}\d){{8}}|2(?:{_GAP}\d){{9}})"
    r")(?!\d)")
# Chữ số emoji (0️⃣9️⃣) hoặc chữ số trong vòng tròn (⓪⑨, ⓿❾), có thể lẫn chữ số thường.
_KEY = r"(?:\uFE0F?\u20E3\uFE0F?)?"
_KEY_GAP = rf"{_KEY}(?:[^\S\n]|[.,\-‐-―_()]){{0,5}}"
STYLED_PHONE = re.compile(
    rf"(?<![0-9])(?:0{_KEY_GAP}(?:[35789](?:{_KEY_GAP}\d){{8}}|2(?:{_KEY_GAP}\d){{9}})"
    rf"|\+?8{_KEY_GAP}4{_KEY_GAP}(?:0{_KEY_GAP})?(?:[35789](?:{_KEY_GAP}\d){{8}}|2(?:{_KEY_GAP}\d){{9}})){_KEY}(?!\d)")
# Dấu phẩy: chỉ nhận đúng độ dài và cách chia nhóm của số Việt Nam, không nằm trong một dãy phẩy dài hơn.
_COMMA = r"\)?(?:[^\S\n]?[,.\-][^\S\n]?|[^\S\n])?"
COMMA_PHONE = re.compile(
    rf"(?<![\w/=&?%#])(?<!\d[.,])\(?(?:\+84{_COMMA}|0)"
    rf"(?:[35789](?:{_COMMA}\d){{8}}|2(?:{_COMMA}\d){{9}})(?!\d|,[1-9]|\.\d)")
_COMMA_GROUPS = {(4, 3, 3), (3, 3, 4), (3, 4, 3), (4, 2, 2, 2), (4, 6), (3, 7), (7, 3),  # di động
                 (3, 4, 4), (3, 3, 5), (3, 8), (3, 2, 3, 3), (4, 3, 4), (4, 7), (5, 3, 3), (5, 6), (5, 2, 2, 2)}  # cố định
_VN_NUMBER = re.compile(r"0(?:[35789]\d{8}|2\d{9})")
# Số Zalo gõ thiếu 1 chữ số: chỉ nhận ngay sau nhãn Zalo (cho phép kèm "số", "sỉ", "lẻ").
ZALO_SHORT = re.compile(
    r"(?<!\w)(?:za[.\-_ ]?l[oô]|zl)(?:[^\S\n]+(?:số|sỉ|lẻ))*[^\S\n]*[:.\-]?[^\S\n]*"
    r"(?P<so>0[35789](?:[ .\-]?\d){7}|[35789]\d{8})(?!\d|[ .,\-]\d|[^\S\n]*(?:đ|vn[dđ]|k\b))", re.I)
_HOTLINE = re.compile(r"(?<!\d)1[89]00[\s.\-]{0,3}$")  # tổng đài 1800/1900 không phải thông tin cá nhân
_URL = re.compile(r"(?:https?://|www\.)\S+|\b(?:[\w-]+\.)+(?:com|vn|net|org|me)/\S+", re.I)
_CHAT_URL = re.compile(r"(?:https?://)?(?:[\w-]+\.)*(?:wa\.me|whatsapp\.com|viber\.com|zalo\.me)/", re.I)
_MOBILE = re.compile(r"0[35789]\d{8}")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
ZALO = re.compile(r"(?:https?://)?zalo\.me/\S+", re.I)


def _fold(text):
    """NFKC từng ký tự nhưng giữ độ dài, để vị trí khớp trùng với bản gốc. Chữ số thập phân mọi hệ chữ thành 0-9."""
    out = []
    for c in text:
        n = unicodedata.normalize("NFKC", c)
        if unicodedata.category(c) == "Nd":
            n = str(unicodedata.decimal(c))
        elif unicodedata.category(c) == "No":  # ①, ²: thường là gạch đầu dòng hoặc số mũ, xem _styled_spans
            n = c
        out.append(n if len(n) == 1 else c)
    return "".join(out)


def _styled_spans(folded):
    plain = "".join(str(unicodedata.digit(c)) if unicodedata.category(c) == "No" and unicodedata.digit(c, None) is not None
                    else c for c in folded)
    for m in STYLED_PHONE.finditer(plain):
        styled = "\u20e3" in m[0] or plain[m.start():m.end()] != folded[m.start():m.end()]
        if styled and not _is_date(re.findall(r"\d+", re.sub("[\uFE0F\u20E3]", "", m[0]))):
            yield m.span()


def _comma_spans(folded):
    for m in COMMA_PHONE.finditer(folded):
        number = re.sub(r"^\(?\+84\)?\W*", "0", m[0])  # +84,912,345,678 thành 0912,345,678
        groups = re.findall(r"\d+", number)
        if "," in m[0] and tuple(map(len, groups)) in _COMMA_GROUPS and _VN_NUMBER.fullmatch("".join(groups)):
            yield m.start() + (m[0][0] == "(" and ")" not in m[0]), m.end()


def _is_date(groups):
    """dd mm yyyy ở đầu, ví dụ 08.12.2026 10:30."""
    return (len(groups) > 2 and 1 <= int(groups[0]) <= 31 and 1 <= int(groups[1]) <= 12
            and re.fullmatch(r"(?:19|20)\d\d", groups[2]) is not None)


def _phone_spans(folded):
    urls = [m.span() for m in _URL.finditer(folded)]
    spans = []
    for m in PHONE.finditer(folded):
        # Trong URL chỉ che số di động viết liền hoặc số trong link nhắn tin, còn lại là mã sản phẩm hoặc ID.
        is_code = any(a <= m.start() < b and not _CHAT_URL.match(folded, a) for a, b in urls) and not _MOBILE.fullmatch(m[0])
        if is_code or _is_date(re.findall(r"\d+", m[0])):
            continue
        spans.append(m.span())
    for m in WIDE_PHONE.finditer(folded):
        start, end = m.span()
        groups = re.findall(r"\d+", m[0])
        if (any(start < b and a < end for a, b in spans) or _is_date(groups) or _HOTLINE.search(folded[:start])
                or max(map(len, groups)) < 3):  # dãy như 05 - 10 - 15 - 20 - 25 không phải số điện thoại
            continue
        if folded[start] == "(" and ")" not in m[0]:
            start += 1
        spans.append((start, end))
    extra = [*_styled_spans(folded), *_comma_spans(folded), *(m.span("so") for m in ZALO_SHORT.finditer(folded))]
    for start, end in extra:
        if (not any(start < b and a < end for a, b in spans + urls) and not _HOTLINE.search(folded[:start])):
            spans.append((start, end))
    return spans


def anonymize(text):
    folded = _fold(text)
    spans = [(m.start(), m.end(), tag)
             for rx, tag in ((ZALO, "[ZALO]"), (EMAIL, "[EMAIL]"))
             for m in rx.finditer(folded)]
    spans += [(start, end, "[SĐT]") for start, end in _phone_spans(folded)]
    out, pos, counts = [], 0, {}
    for s, e, tag in sorted(spans):
        if s < pos:  # khớp chồng (vd số nằm trong link Zalo): bỏ qua
            continue
        out += [text[pos:s], tag]
        pos = e
        counts[tag] = counts.get(tag, 0) + 1
    out.append(text[pos:])
    return "".join(out), counts


def _test():
    assert anonymize("Liên hệ 0988.208.550 nhé")[0] == "Liên hệ [SĐT] nhé"
    assert anonymize("Zalo 0343 428 548")[0] == "Zalo [SĐT]"
    assert anonymize("+84 912 345 678")[0] == "[SĐT]"
    assert anonymize("Zalo: (+84) 334.816.561 #x")[0] == "Zalo: [SĐT] #x"
    assert anonymize("Hotline: +(84) 898 898 875")[0] == "Hotline: [SĐT]"
    assert anonymize("shopee.vn/shop/322824611")[0] == "shopee.vn/shop/322824611"  # ID shop, không phải SĐT
    assert anonymize("SĐT: 𝟎𝟗𝟖𝟖𝟐𝟎𝟖𝟓𝟓𝟎")[0] == "SĐT: [SĐT]"
    assert anonymize("a@b.vn và https://zalo.me/g/fxogir056")[0] == "[EMAIL] và [ZALO]"
    for phone in ("(028) 1234 5678", "(028)12345678", "(024) 12.345.678", "02513) 12.34.56", "(0251) 123 4567", "028 - 1234 - 5678",
                  "0912.   345.   678", "0912  345   678", "0912 - 345 - 678", "0912..345..678", "(0912) 345 678", "0912–345–678",
                  "+84 912 345 678", "+84  912  345  678", "+84 (0) 912 345 678", "(+84) 28 1234 5678", "+84 - 28 - 1234 5678",
                  "+84912345678", "84912345678"):
        assert anonymize(f"Gọi {phone} nhé")[0] == "Gọi [SĐT] nhé", phone
    assert anonymize("Gọi 0912  345  678 - 0987  654  321.")[0] == "Gọi [SĐT] - [SĐT]."
    assert anonymize("ĐT (0912  345  678)")[0] == "ĐT ([SĐT])"
    assert anonymize("https://wa.me/84912345678")[0] == "https://wa.me/[SĐT]"
    for keep in (
        "Giá 1.199.000k", "mua 3 tặng 1 = 199K", "Giảm 40% 2026", "#b1220000vien",
        "Số công bố: 1827/2022/ĐKSP", "0912/2022/ĐKSP - 345678", "000123456/21/CBMP-HCM", "GPQC 0123/2023/XNQC-ATTP",
        "Giá 350.000 - 450.000 đ", "0đ - 1.200.000đ", "từ 900  000 đến 1  200  000 đồng",
        "Từ 08/12/2026 - 31/12/2026", "08.12.2026 10:30", "08 - 12 - 2026  10h", "HSD 09-10-2027  15",
        "Chai 100ml, 250 ml, 500 ml", "Hộp 03 vỉ x 10 viên, 0.5 mg - 500 mg", "05  -  10  -  15  -  20  -  25 ml",
        "Vitamin C 1000mg, Kẽm 08 mg, D3 800 IU", "Tổng đài 1800 1234", "1900 123456", "1900 0912  34  56  78", "Hotline 1800.1234 - 1900.5678",
        "https://tiki.vn/p/0123456789?spid=0123456790", "https://shopee.vn/product/322824611/02345678901",
        "https://a.vn/x?id=12345678901", "tiki.vn/abc-p123456789.html",
    ):
        assert anonymize(keep)[0] == keep, keep
    key = lambda number: re.sub(r"(\d)", "\\1\uFE0F\u20E3", number)
    circled = lambda number, zero, one: "".join(zero if c == "0" else chr(ord(one) + int(c) - 1) for c in number)
    for phone in (  # emoji, chữ số Unicode khác, dấu phẩy
        key("0912345678"), key("0912 345 678"), key("0912.345.678"), key("02812345678"), key("0 9 1 2 3 4 5 6 7 8"), "+" + key("84912345678"),
        "0912345678".replace("0", "0\u20E3"), key("0912") + "345678", circled("0912345678", "⓪", "①"), circled("0912345678", "⓿", "❶"),
        "０９１２３４５６７８", "０９１２ ３４５ ６７８", "٠٩١٢٣٤٥٦٧٨", "०९१२३४५६७८", "𝟶𝟿𝟷𝟸 𝟹𝟺𝟻 𝟼𝟽𝟾", "０９１２，３４５，６７８",
        "0912,345,678", "0912, 345, 678", "091,234,5678", "0912,34,56,78", "028,1234,5678", "(028),1234,5678", "+84,912,345,678", "0912,345.678",
    ):
        assert anonymize(f"Gọi {phone} nhé")[0] == "Gọi [SĐT] nhé", phone
    assert anonymize("Gọi 0912,345,678 - 0987,654,321, cảm ơn")[0] == "Gọi [SĐT] - [SĐT], cảm ơn"
    assert anonymize("1️⃣0912345678 ①0912345678 ❶0912345678")[0] == "1️⃣[SĐT] ①[SĐT] ❶[SĐT]"  # gạch đầu dòng
    for label in ("Zalo ", "zalo: ", "ZALO:", "Za.lo ", "Zalô ", "ZL: ", "Zalo số ", "Zalo sỉ lẻ "):
        for short in ("091234567", "0912 345 67", "912345678"):
            assert anonymize(label + short)[0] == label + "[SĐT]", label + short
    for keep in (
        key("1") + " Uống sáng " + key("2") + " Uống tối", key("1 2 3 4 5 6 7 8 9 10"), key("0123456789"), key("19001234"), key("18001234"),
        "Giảm " + key("50") + "% còn " + key("350000") + "đ", key("08-12-2026 10"), key("0912345"), "①②③④⑤⑥⑦⑧⑨⑩", "❶ 100ml ❷ 200ml",
        "Giá １９９．０００đ", "Số công bố １８２７/２０２２/ĐKSP", "１９００ １２３４", "Từ ０８/１２/２０２６", "10² 10³ m²",
        "Giá 1,199,000đ", "350,000,000 đ", "0,350,000,000", "1,035,120,4500", "0912,345,678,901", "0912,345", "05,10,15,20,25", "03, 05, 08, 10, 12",
        "035,12,45,678", "0.5, 10, 20, 50 mg", "size 035, 036, 037, 038", "1800,1234", "08,12,2026", "Lô 0912,345,67",
        "https://a.vn/x?ids=0912,345,678",
        "091234567", "Mã đơn 091234567", "SĐT 091234567", "Zalo shop, mã 091234567", "Zalo\n091234567", "Zalo 350.000.000đ", "Zalo 350000000đ",
        "Zalo 09123456", "Zalo 1900 1234", "zalo 123456789", "Gazalo 091234567",
    ):
        assert anonymize(keep)[0] == keep, keep
    print("OK")


def main(path):
    src = Path(path)
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8-sig").splitlines()]
    total, changed, examples = {}, 0, []
    for r in rows:
        new, counts = anonymize(r["post_text"])
        if counts:
            changed += 1
            examples.append((r["post_text"], new))
            for k, v in counts.items():
                total[k] = total.get(k, 0) + v
        r["post_text"] = new
    out = src.with_suffix(".anon.jsonl")
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{out}: {len(rows)} dòng, {changed} dòng bị che | {total}")
    for old, new in random.Random(0).sample(examples, min(5, len(examples))):
        i = new.find("[")
        print("-", new[max(0, i - 40): i + 40].replace("\n", " "))


if __name__ == "__main__":
    _test() if sys.argv[1:] == ["--test"] else main(sys.argv[1])
