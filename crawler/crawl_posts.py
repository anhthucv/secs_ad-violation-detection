"""Crawl bài đăng quảng cáo thực phẩm chức năng (TikTok / YouTube / Facebook video) bằng yt-dlp.

Mỗi dòng trong sources.txt là một nguồn: URL video, URL kênh/user, hoặc truy vấn tìm kiếm
dạng "ytsearch50:thực phẩm chức năng giảm cân". Kết quả ghi nối tiếp vào posts.jsonl
(1 bài / dòng), media lưu ở media/. Chạy lại sẽ bỏ qua post_id đã có.

    python crawl_posts.py sources.txt -o data
    python crawl_posts.py sources.txt -o data --skip-media
"""
import argparse
import json
import re
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

# Nhóm sản phẩm đoán theo từ khóa; annotator sửa lại khi gán nhãn.
CATEGORY_KEYWORDS = {
    "giam_can": ["giảm cân", "giảm mỡ", "tiêu mỡ", "eo thon", "detox"],
    "tang_can_chieu_cao": ["tăng cân", "tăng chiều cao", "biếng ăn"],
    "xuong_khop": ["xương khớp", "thoái hóa", "thoát vị", "glucosamine", "canxi", "đau lưng"],
    "sinh_ly": ["sinh lý", "sinh lực", "bổ thận", "tráng dương", "testosterone"],
    "tieu_hoa": ["dạ dày", "đại tràng", "tiêu hóa", "men vi sinh", "táo bón", "trào ngược"],
    "tim_mach_tieu_duong": ["tiểu đường", "đường huyết", "huyết áp", "mỡ máu", "cholesterol", "tim mạch"],
    "lam_dep": ["trắng da", "collagen", "nám", "glutathione", "rụng tóc", "nội tiết"],
    "gan": ["giải độc gan", "men gan", "mát gan", "bổ gan"],
    "than_kinh_giac_ngu": ["mất ngủ", "giấc ngủ", "trí nhớ", "bổ não", "tuần hoàn não", "đau đầu"],
    "mien_dich": ["miễn dịch", "đề kháng", "vitamin", "ung thư", "đông trùng"],
}
CATEGORY_RE = {
    cat: re.compile(r"\b(?:" + "|".join(map(re.escape, kws)) + r")\b") for cat, kws in CATEGORY_KEYWORDS.items()
}

ANNOTATION_FIELDS = ["claim_text", "claim_type", "evidence_url", "evidence_excerpt",
                     "label", "annotator", "annotation_reason"]


def normalize_text(text):
    """Gỡ chữ biến thể né kiểm duyệt: 𝐕𝐢𝐞̂𝐧 (Unicode toán học) → viên, "C.ân" / "M.ỡ" → cân / mỡ. Chỉ dùng để khớp từ khóa."""
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"(?<=[^\W\d])\.(?=[^\W\d])", "", text)


def guess_category(text):
    text = normalize_text(text)
    hits = {cat: len(rx.findall(text)) for cat, rx in CATEGORY_RE.items()}
    best = max(hits, key=hits.get)
    return best if hits[best] else "khac"


def post_date(info):
    if info.get("timestamp"):
        return datetime.fromtimestamp(info["timestamp"], timezone.utc).isoformat()
    d = info.get("upload_date")  # YYYYMMDD
    return f"{d[:4]}-{d[4:6]}-{d[6:]}" if d else None


def to_record(info):
    title, desc = info.get("title") or "", info.get("description") or ""
    # TikTok/Facebook: title chỉ là caption bị cắt ngắn → dùng description; YouTube cần cả hai.
    text = desc if title and desc.startswith(title.rstrip(". …")) else "\n".join(t for t in (title, desc) if t)
    # yt-dlp vẫn điền filepath dự kiến khi skip_download/không có format → chỉ nhận file có thật
    paths = [d.get("filepath") for d in info.get("requested_downloads") or []]
    paths += [t.get("filepath") for t in reversed(info.get("thumbnails") or [])]  # quảng cáo ảnh: ảnh = thumbnail
    media = next((p for p in paths if p and Path(p).exists()), None)
    platform = info.get("extractor_key", "").lower()
    rec = {
        "post_id": f"{platform}:{info['id']}",
        "platform": platform,
        "post_date": post_date(info),
        "post_text": text,
        "media_path": media,
        "post_url": info.get("webpage_url"),
        "comments": info.get("comment_count"),
        "likes": info.get("like_count"),
        "shares": info.get("repost_count"),
        "product_category": guess_category(text),
    }
    rec.update(dict.fromkeys(ANNOTATION_FIELDS))
    rec["review_status"] = "unreviewed"
    return rec


def read_sources(path):
    """Mỗi dòng: "<nguồn>" hoặc "<nguồn>\\t<post_date>" (ngày dự phòng khi nền tảng không trả ngày)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    rows = [(l.strip().split("\t") + [""])[:2] for l in lines if l.strip() and not l.lstrip().startswith("#")]
    return [(src.strip(), date.strip() or None) for src, date in rows]


def load_seen(posts_file):
    if not posts_file.exists():
        return set()
    seen = set()
    for n, line in enumerate(posts_file.read_text(encoding="utf-8").splitlines(), 1):
        try:
            seen.add(json.loads(line)["post_id"])
        except (ValueError, KeyError):  # dòng ghi dở khi bị tắt ngang: bỏ qua thay vì crash mọi lần chạy sau
            if line.strip():
                print(f"[cảnh báo] {posts_file} dòng {n} hỏng, bỏ qua")
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sources")
    ap.add_argument("-o", "--out", default="data")
    ap.add_argument("--skip-media", action="store_true", help="chỉ lấy metadata, không tải video/ảnh")
    ap.add_argument("--cookies", help="cookies.txt (Netscape) nếu nền tảng đòi đăng nhập")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # console Windows mặc định cp1252, lỗi khi in tiếng Việt

    import yt_dlp

    out = Path(args.out)
    (out / "media").mkdir(parents=True, exist_ok=True)
    posts_file = out / "posts.jsonl"
    seen = load_seen(posts_file)

    opts = {
        "quiet": True, "noprogress": True, "ignoreerrors": True, "cookiefile": args.cookies,
        "sleep_interval_requests": 1, "sleep_interval": 2, "max_sleep_interval": 5,
        "skip_download": args.skip_media,
        "format": "b[height<=720]/b",  # file đơn có sẵn audio+video, không cần ffmpeg
        "ignore_no_formats_error": True,
        "outtmpl": str(out / "media" / "%(extractor_key)s_%(id)s.%(ext)s"),
    }
    ydl = yt_dlp.YoutubeDL(opts)
    # không tải được video (quảng cáo chỉ có ảnh, YouTube thiếu JS runtime): giữ metadata + ảnh thumbnail
    meta_only = yt_dlp.YoutubeDL({**opts, "skip_download": True, "writethumbnail": not args.skip_media})

    def process(ydl_, entry):
        try:
            return ydl_.process_ie_result(entry, download=True)
        except yt_dlp.utils.YoutubeDLError as ex:  # ignoreerrors không bọc process_ie_result
            print(f"  [lỗi] {entry.get('id')}: {ex}")
            return None

    with posts_file.open("a", encoding="utf-8") as f:
        for src, date_hint in read_sources(args.sources):
            # process=False: playlist/search chỉ trả entry thô, link lẻ không bị fetch 2 lần
            listing = ydl.extract_info(src, download=False, process=False)
            if not listing:
                print(f"[skip] {src}")
                continue
            print(f"[source] {src}")
            entries = listing["entries"] if listing.get("_type") == "playlist" else [listing]
            for e in entries:
                if not e:
                    continue
                pid = f"{(e.get('ie_key') or e.get('extractor_key') or '').lower()}:{e.get('id')}"
                if pid in seen:
                    continue
                info = process(ydl, e)
                if not info and not args.skip_media:
                    info = process(meta_only, e)
                if not info:
                    continue
                rec = to_record(info)
                rec["post_date"] = rec["post_date"] or date_hint
                if rec["post_id"] in seen:
                    continue
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()  # ghi từng bài để crash giữa chừng không mất dữ liệu đã crawl
                seen.add(rec["post_id"])
                print(f"  + {rec['post_id']} [{rec['product_category']}]")


if __name__ == "__main__":
    main()
