from ad_library import ad_to_info, media_url, parse_ads
from crawl_posts import to_record

# rút gọn từ JSON thật của Ad Library (11/2026)
IMAGE_AD = {"ad_archive_id": "2648163428934614", "start_date": 1786863600, "page_name": "Pharma360",
            "snapshot": {"title": "Pharma360", "body": {"text": "Viên uống bổ xương khớp"}, "page_like_count": 89547,
                         "images": [{"original_image_url": "https://scontent/a.jpg"}], "videos": [], "cards": []}}
CAROUSEL_AD = {"ad_archive_id": "7", "start_date": 1786863600, "snapshot": {
    "body": {"text": ""}, "images": [], "videos": [],
    "cards": [{"body": "Thẻ 1 giảm cân", "video_sd_url": "https://video/1.mp4"}, {"body": "Thẻ 1 giảm cân"}]}}


def test_parse_ads_dedup():
    assert [a["ad_archive_id"] for a in parse_ads([{"x": [IMAGE_AD, IMAGE_AD]}, {"y": CAROUSEL_AD}])] == \
        ["2648163428934614", "7"]


def test_image_ad_record():
    assert media_url(IMAGE_AD["snapshot"]) == ("https://scontent/a.jpg", ".jpg")
    r = to_record(ad_to_info(IMAGE_AD))
    assert r["post_id"] == "facebookads:2648163428934614" and r["platform"] == "facebookads"
    assert r["post_text"] == "Pharma360\nViên uống bổ xương khớp" and r["product_category"] == "xuong_khop"
    assert r["post_date"].startswith("2026-08-16")
    assert r["post_url"].endswith("?id=2648163428934614")
    assert r["likes"] is None  # không lấy page_like_count làm lượt thích quảng cáo


def test_carousel_ad():
    assert media_url(CAROUSEL_AD["snapshot"]) == ("https://video/1.mp4", ".mp4")
    assert ad_to_info(CAROUSEL_AD)["description"] == "Thẻ 1 giảm cân"
