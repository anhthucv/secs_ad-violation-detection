"""Crawl bài đăng trong group / fanpage Facebook (cả bài chỉ có chữ hoặc ảnh) bằng Playwright.

Không đọc selector HTML (đổi liên tục) mà bắt JSON Facebook tự tải: GraphQL khi cuộn
+ JSON nhúng trong trang. Ghi chung data/posts.jsonl với crawl_posts.py, cùng bộ trường.

    python fb_feed.py --login                       # mở trình duyệt, tự đăng nhập rồi đóng cửa sổ
    python fb_feed.py https://www.facebook.com/groups/<id> -o data --scrolls 30

Nên dùng tài khoản phụ: crawl khi đăng nhập vi phạm điều khoản Facebook, có thể bị khóa.
Thư mục profile chứa phiên đăng nhập, đừng chia sẻ.
"""
import argparse
import json
import random
import sys
from pathlib import Path

from crawl_posts import load_seen, to_record

PROFILE_DIR = Path(__file__).with_name(".fb_profile")


def is_comment(d):
    # node bình luận không có __typename; trên feed có "depth", trên trang bài viết thì không
    return isinstance(d.get("body"), dict) and ("depth" in d or "author" in d)


def first(o, key, ok=lambda v: v is not None, shared=False):
    """Giá trị đầu tiên của `key` thỏa `ok` trong cây JSON, bỏ qua bình luận; shared=False bỏ qua bài được share lại."""
    if isinstance(o, dict):
        if is_comment(o):
            return None
        if key in o and ok(o[key]):
            return o[key]
        children = [v for k, v in o.items() if shared or k != "attached_story"]
    elif isinstance(o, list):
        children = o
    else:
        return None
    for v in children:
        found = first(v, key, ok, shared)
        if found is not None:
            return found
    return None


def has(field):
    return lambda v: isinstance(v, dict) and v.get(field) is not None


def find_all(o, pred, out=None):
    out = [] if out is None else out
    if isinstance(o, dict):
        if pred(o):
            out.append(o)
            return out  # node đã khớp chứa bản sao của chính nó bên trong, không lấy lại
        o = o.values()
    if isinstance(o, (list, type({}.values()))):
        for v in o:
            find_all(v, pred, out)
    return out


def count(o, key, field="count"):
    v = first(o, key, has(field))
    return v[field] if v else None


def story_to_info(s):
    """Node Story của Facebook → dict dạng info của yt-dlp để dùng lại to_record."""
    # bài share lại thường không có chữ/ảnh riêng → lấy của bài gốc (thường chính là quảng cáo)
    msg = first(s, "message", has("text")) or first(s, "message", has("text"), shared=True)
    photo = first(s, "photo_image", has("uri")) or first(s, "photo_image", has("uri"), shared=True)
    if not photo:  # bài album: ảnh nằm ở all_subattachments.nodes[].media.image
        album = first(s, "all_subattachments", shared=True)
        photo = first(album, "image", has("uri"), shared=True)
    return {
        "id": s["post_id"],
        "extractor_key": "Facebook",
        "description": msg["text"] if msg else None,
        "timestamp": first(s, "creation_time"),
        "webpage_url": s.get("permalink_url") or first(s, "wwwURL") or first(s, "permalink_url"),
        "comment_count": count(s, "comments", "total_count"),
        "like_count": count(s, "reaction_count"),
        "repost_count": count(s, "share_count"),
        "_image_url": (photo or {}).get("uri"),
    }


def parse_stories(docs):
    stories = {}
    for d in docs:
        for s in find_all(d, lambda o: o.get("__typename") == "Story" and o.get("post_id")):
            stories.setdefault(s["post_id"], s)
    return list(stories.values())


def json_lines(text):
    docs = []
    for line in text.splitlines():  # GraphQL trả nhiều JSON nối nhau theo dòng
        try:
            docs.append(json.loads(line))
        except ValueError:
            pass
    return docs


def crawl(ctx, url, scrolls, posts_file, media_dir, seen, skip_media):
    page = ctx.new_page()
    docs = []

    def on_response(r):
        if "/api/graphql" in r.url:
            try:
                docs.extend(json_lines(r.text()))
            except Exception:  # response bị huỷ khi chuyển trang
                pass

    page.on("response", on_response)
    page.goto(url, wait_until="domcontentloaded")
    page.wait_for_timeout(6000)
    for t in page.eval_on_selector_all('script[type="application/json"]', "els => els.map(e => e.textContent)"):
        docs.extend(json_lines(t))

    new = 0
    with posts_file.open("a", encoding="utf-8") as f:
        for i in range(scrolls + 1):
            for s in parse_stories(docs):
                info = story_to_info(s)
                pid = f"facebook:{info['id']}"
                if pid in seen:
                    continue
                img = info.pop("_image_url")
                if img and not skip_media:
                    path = media_dir / f"Facebook_{info['id']}.jpg"
                    try:
                        resp = ctx.request.get(img)
                        if resp.ok:
                            path.write_bytes(resp.body())
                            info["requested_downloads"] = [{"filepath": str(path)}]
                    except Exception as ex:  # lỗi mạng 1 ảnh không được làm dừng cả lần crawl
                        print(f"  [ảnh lỗi] {info['id']}: {ex}")
                rec = to_record(info)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                seen.add(pid)
                new += 1
                print(f"  + {pid} [{rec['product_category']}]")
            docs.clear()
            if i < scrolls:
                page.mouse.wheel(0, 8000)
                page.wait_for_timeout(random.randint(2500, 5000))  # cuộn chậm, ngẫu nhiên cho đỡ bị chặn
    page.close()
    print(f"[{url}] {new} bài mới")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("urls", nargs="*", help="URL group / fanpage")
    ap.add_argument("-o", "--out", default="data")
    ap.add_argument("--scrolls", type=int, default=20)
    ap.add_argument("--skip-media", action="store_true")
    ap.add_argument("--login", action="store_true", help="mở trình duyệt để đăng nhập thủ công")
    ap.add_argument("--headless", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    from playwright.sync_api import sync_playwright

    out = Path(args.out)
    (out / "media").mkdir(parents=True, exist_ok=True)
    posts_file = out / "posts.jsonl"
    with sync_playwright() as p:
        ctx = p.chromium.launch_persistent_context(
            PROFILE_DIR, headless=args.headless and not args.login, locale="vi-VN")
        if args.login:
            page = ctx.pages[0] if ctx.pages else ctx.new_page()
            page.goto("https://www.facebook.com/login")
            print("Đăng nhập trong cửa sổ trình duyệt, xong thì đóng cửa sổ.")
            page.wait_for_event("close", timeout=0)
        seen = load_seen(posts_file)
        for url in args.urls:
            crawl(ctx, url, args.scrolls, posts_file, out / "media", seen, args.skip_media)
        ctx.close()


if __name__ == "__main__":
    main()
