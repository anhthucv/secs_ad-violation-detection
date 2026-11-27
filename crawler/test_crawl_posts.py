from crawl_posts import guess_category, load_seen, normalize_text, read_sources, to_record


def test_load_seen_skips_broken_line(tmp_path):
    p = tmp_path / "posts.jsonl"
    p.write_text('{"post_id": "facebook:1"}\n\n{"post_id": "faceb', encoding="utf-8")
    assert load_seen(p) == {"facebook:1"}


def test_read_sources(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("# c\nytsearch3:a b\nhttps://x/?id=1\t2026-06-22\n\n", encoding="utf-8")
    assert read_sources(p) == [("ytsearch3:a b", None), ("https://x/?id=1", "2026-06-22")]


def test_to_record_tiktok(tmp_path):
    media = tmp_path / "TikTok_123.mp4"
    media.write_bytes(b"x")
    info = {
        "id": "123", "extractor_key": "TikTok", "title": "Viên uống giảm cân",
        "description": "Viên uống giảm cân, tiêu mỡ cấp tốc #giamcan", "timestamp": 1700000000,
        "webpage_url": "https://www.tiktok.com/@x/video/123", "comment_count": 5, "like_count": 10,
        "repost_count": 2, "requested_downloads": [{"filepath": str(media)}],
    }
    r = to_record(info)
    assert r["post_id"] == "tiktok:123"
    assert r["post_text"] == info["description"]
    assert r["post_date"].startswith("2023-11-14")
    assert (r["comments"], r["likes"], r["shares"]) == (5, 10, 2)
    assert r["media_path"].endswith("TikTok_123.mp4")
    assert r["product_category"] == "giam_can"
    assert r["label"] is None and r["review_status"] == "unreviewed"


def test_youtube_keeps_title_and_desc():
    r = to_record({"id": "a", "extractor_key": "Youtube", "title": "Review xương khớp",
                   "description": "Link mua hàng", "upload_date": "20250102",
                   "requested_downloads": [{"filepath": "khong_ton_tai.NA"}]})
    assert r["post_text"] == "Review xương khớp\nLink mua hàng"
    assert r["post_date"] == "2025-01-02" and r["media_path"] is None


def test_obfuscated_text():
    assert normalize_text("𝐕𝐢ê.𝐧 𝐔.ố𝐧𝐠 C.ân giảm, giá 1.000đ") == "viên uống cân giảm, giá 1.000đ"
    assert guess_category("💥TẤN CÔNG M.Ỡ NỘI TẠNG, 𝐠𝐢𝐚̉𝐦 𝐜𝐚̂𝐧") == "giam_can"


def test_category():
    assert guess_category("Hỗ trợ ổn định ĐƯỜNG HUYẾT, hạ huyết áp") == "tim_mach_tieu_duong"
    assert guess_category("gần đây trời đẹp") == "khac"  # "gần" không khớp "gan"
