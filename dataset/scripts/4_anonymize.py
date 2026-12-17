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
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
ZALO = re.compile(r"(?:https?://)?zalo\.me/\S+", re.I)


def _fold(text):
    """NFKC từng ký tự nhưng giữ độ dài, để vị trí khớp trùng với bản gốc."""
    out = []
    for c in text:
        n = unicodedata.normalize("NFKC", c)
        out.append(n if len(n) == 1 else c)
    return "".join(out)


def anonymize(text):
    folded = _fold(text)
    spans = [(m.start(), m.end(), tag)
             for rx, tag in ((ZALO, "[ZALO]"), (EMAIL, "[EMAIL]"), (PHONE, "[SĐT]"))
             for m in rx.finditer(folded)]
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
    for keep in ("Giá 1.199.000k", "mua 3 tặng 1 = 199K", "Giảm 40% 2026", "#b1220000vien"):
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
