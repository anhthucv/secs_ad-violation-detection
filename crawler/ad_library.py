"""Crawl quảng cáo đang chạy ở Việt Nam từ Meta Ad Library theo từ khóa (không cần đăng nhập).

Đọc JSON trang tìm kiếm tự tải (mỗi quảng cáo có snapshot: nội dung, ảnh, video, ngày bắt đầu chạy)
rồi ghi thẳng vào data/posts.jsonl, cùng bộ trường với crawl_posts.py / fb_feed.py.

    python ad_library.py "thực phẩm chức năng" "viên uống xương khớp" -o data --scrolls 10

Ad Library không công khai tương tác của quảng cáo → comments / likes / shares = None.
Mỗi bản ghi có thêm search_keyword (từ khóa tìm ra quảng cáo) để báo cáo cách lấy mẫu.
"""
import argparse
import json
import sys
from pathlib import Path
from urllib.parse import quote

from crawl_posts import load_seen, to_record
from fb_feed import find_all, json_lines

SEARCH_URL = ("https://www.facebook.com/ads/library/?active_status=active&ad_type=all&country=VN"
              "&media_type=all&search_type={search_type}&q={q}")
AD_URL = "https://www.facebook.com/ads/library/?id="


def parse_ads(docs):
    ads = {}
    for d in docs:
        for a in find_all(d, lambda o: "ad_archive_id" in o and isinstance(o.get("snapshot"), dict)):
            ads.setdefault(a["ad_archive_id"], a)
    return list(ads.values())


def media_url(snap):
    """Video (ưu tiên bản SD cho nhẹ) rồi đến ảnh; quảng cáo carousel lấy thẻ đầu tiên."""
    for item in snap.get("videos") or []:
        if item.get("video_sd_url") or item.get("video_hd_url"):
            return item.get("video_sd_url") or item.get("video_hd_url"), ".mp4"
    for item in (snap.get("images") or []) + (snap.get("cards") or []):
        if item.get("video_sd_url") or item.get("video_hd_url"):
            return item.get("video_sd_url") or item.get("video_hd_url"), ".mp4"
        if item.get("original_image_url") or item.get("resized_image_url"):
            return item.get("original_image_url") or item.get("resized_image_url"), ".jpg"
    return None, None


def ad_to_info(ad):
    snap = ad["snapshot"]
    body = (snap.get("body") or {}).get("text") or ""
    if not body:  # carousel: nội dung nằm trong từng thẻ
        body = "\n".join(dict.fromkeys(c["body"] for c in snap.get("cards") or [] if c.get("body")))
    return {
        "id": ad["ad_archive_id"],
        "extractor_key": "FacebookAds",
        "title": snap.get("title") or "",
        "description": body,
        "timestamp": ad.get("start_date"),
        "webpage_url": AD_URL + ad["ad_archive_id"],
    }


def search(page, keyword, scrolls, search_type):
    docs = []

    def on_response(r):
        if "/api/graphql" in r.url:
            try:
                docs.extend(json_lines(r.text()))
            except Exception:  # response bị huỷ khi chuyển trang
                pass

    page.on("response", on_response)
    page.goto(SEARCH_URL.format(search_type=search_type, q=quote(keyword)), wait_until="domcontentloaded")
    page.wait_for_timeout(6000)
    for t in page.eval_on_selector_all('script[type="application/json"]', "els => els.map(e => e.textContent)"):
        docs.extend(json_lines(t))
    for _ in range(scrolls):  # kết quả tải thêm khi cuộn (~10-30 quảng cáo mỗi lần)
        page.mouse.wheel(0, 20000)
        page.wait_for_timeout(3000)
    page.remove_listener("response", on_response)
    return parse_ads(docs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("keywords", nargs="+")
    ap.add_argument("-o", "--out", default="data")
    ap.add_argument("--scrolls", type=int, default=10)
    ap.add_argument("--skip-media", action="store_true")
    ap.add_argument("--any-word", action="store_true",
                    help="khớp từng từ thay vì đúng cụm từ (nhiều kết quả hơn nhưng lẫn quảng cáo không liên quan)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    from playwright.sync_api import sync_playwright

    out = Path(args.out)
    media_dir = out / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    posts_file = out / "posts.jsonl"
    seen = load_seen(posts_file)
    search_type = "keyword_unordered" if args.any_word else "keyword_exact_phrase"

    with sync_playwright() as p, posts_file.open("a", encoding="utf-8") as f:
        browser = p.chromium.launch()
        page = browser.new_page(locale="vi-VN")
        for kw in args.keywords:
            ads = search(page, kw, args.scrolls, search_type)
            new = 0
            for ad in ads:
                info = ad_to_info(ad)
                pid = f"facebookads:{info['id']}"
                if pid in seen:
                    continue
                url, ext = media_url(ad["snapshot"])
                if url and not args.skip_media:
                    path = media_dir / f"FacebookAds_{info['id']}{ext}"
                    try:
                        if not path.exists():
                            resp = page.context.request.get(url, timeout=120_000)
                            if resp.ok:
                                path.write_bytes(resp.body())
                        info["requested_downloads"] = [{"filepath": str(path)}]
                    except Exception as ex:  # lỗi mạng 1 file không được làm dừng cả lần crawl
                        print(f"  [media lỗi] {info['id']}: {ex}")
                rec = to_record(info)
                rec["search_keyword"] = kw  # quảng cáo khớp nhiều từ khóa chỉ giữ từ khóa gặp đầu tiên
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                seen.add(pid)
                new += 1
            print(f"[{kw}] {len(ads)} quảng cáo, {new} mới")
        browser.close()


if __name__ == "__main__":
    main()
