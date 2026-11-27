from crawl_posts import to_record
from fb_feed import parse_stories, story_to_info

# rút gọn từ JSON thật của Facebook (10/2026)
FEEDBACK = {"comet_ufi_summary_and_actions_renderer": {"feedback": {
    "reaction_count": {"count": 1895}, "top_reactions": {"edges": [{"reaction_count": 1162}]},
    "share_count": {"count": 327}, "comment_rendering_instance": {"comments": {"total_count": 93}}}}}
STORY = {
    "__typename": "Story", "post_id": "1671157847712918",
    "permalink_url": "https://www.facebook.com/NASA/posts/pfbid02",
    "comet_sections": {
        "content": {"story": {"__typename": "Story", "post_id": "1671157847712918",
                              "comet_sections": {"message": {"__typename": "RenderingStrategy"}},
                              "message": {"text": "Viên uống giảm cân cấp tốc"},
                              "attachments": [{"styles": {"attachment": {"media": {
                                  "__typename": "Photo", "photo_image": {"uri": "https://scontent/x.jpg"}}}}}]}},
        "timestamp": {"story": {"creation_time": 1793304901}},
        "feedback": {"story": {"story_ufi_container": {"story": {"feedback_context": {
            "feedback_target_with_context": FEEDBACK,
            "interesting_top_level_comments": [
                {"comment": {"depth": 0, "body": {"text": "uống 2 tuần giảm 5kg"},
                             "created_time": 1, "message": {"text": "không được lấy"}}}]}}}}},
    },
}
SHARED = {
    "__typename": "Story", "post_id": "2", "permalink_url": "https://www.facebook.com/x/posts/2",
    "comet_sections": {"content": {"story": {"message": None, "attached_story": {
        "comet_sections": {"message": {"__typename": "RenderingStrategy"}},
        "message": {"text": "Bài gốc: hỗ trợ xương khớp"},
        "attachments": [{"media": {"photo_image": {"uri": "https://scontent/goc.jpg"}}}]}}},
        "timestamp": {"story": {"creation_time": 1793304901}}},
}


def test_story_fields():
    stories = parse_stories([{"data": {"node": STORY}}, {"again": STORY}])
    assert len(stories) == 1  # node lồng nhau và trùng lặp chỉ tính một lần
    info = story_to_info(stories[0])
    assert info["_image_url"] == "https://scontent/x.jpg"
    r = to_record(info)
    assert r["post_id"] == "facebook:1671157847712918" and r["platform"] == "facebook"
    assert r["post_text"] == "Viên uống giảm cân cấp tốc" and r["product_category"] == "giam_can"
    assert r["post_date"].startswith("2026-10-29")
    assert (r["comments"], r["likes"], r["shares"]) == (93, 1895, 327)
    assert "comment_texts" not in r
    assert r["post_url"].endswith("pfbid02") and r["review_status"] == "unreviewed"


def test_album_image():
    s = {"__typename": "Story", "post_id": "3", "attachments": [{"styles": {"attachment": {"all_subattachments": {
        "nodes": [{"media": {"__typename": "Photo", "image": {"uri": "https://scontent/a1.jpg"}}}]}}}}]}
    assert story_to_info(s)["_image_url"] == "https://scontent/a1.jpg"


def test_shared_post_uses_original():
    info = story_to_info(parse_stories([SHARED])[0])
    assert info["description"] == "Bài gốc: hỗ trợ xương khớp"
    assert info["_image_url"] == "https://scontent/goc.jpg"
    assert info["like_count"] is None
