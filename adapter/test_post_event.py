import json
import re
import unittest
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from jsonschema import Draft7Validator, FormatChecker

from adapter.post_event import to_post_event

SCHEMA = json.loads((Path(__file__).parent.parent / "contracts" / "post-event.schema.json").read_text(encoding="utf-8"))
ENVELOPE = {"event_id": "event-0001", "replay_run_id": "run-0001", "ingested_at": "2026-12-06T02:00:00Z"}
LABELS = {"claim_text": None, "claim_type": None, "evidence_url": None, "evidence_excerpt": None, "label": None,
          "annotator": None, "annotation_reason": None, "review_status": "unreviewed"}

FORMAT_CHECKER = FormatChecker()


@FORMAT_CHECKER.checks("date-time")
def _check_dt(val):
    if not isinstance(val, str):
        return True
    if not re.search(r"(Z|[+-]\d{2}:\d{2})$", val):
        return False
    try:
        datetime.fromisoformat(val.replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


@FORMAT_CHECKER.checks("uri")
def _check_uri(val):
    if not isinstance(val, str):
        return True
    parsed = urlparse(val)
    return bool(parsed.scheme and parsed.netloc)


def adapt(**row):
    base = {"post_id": "facebookads:111", "post_text": "Viên uống hỗ trợ xương khớp", "platform": "facebook",
            "post_date": "2026-11-02T07:02:34+00:00", "post_url": "https://www.facebook.com/ads/library/?id=111",
            "likes": None, "comments": None, "shares": None, "media_path": None,
            "product_category": "xuong_khop", "search_keyword": "chữa khỏi", **LABELS}
    event = to_post_event({**base, **row}, **ENVELOPE)
    errors = [e.message for e in Draft7Validator(SCHEMA, format_checker=FORMAT_CHECKER).iter_errors(event)]
    assert not errors, errors
    return event


class PostEventTest(unittest.TestCase):
    def test_video_ad_with_windows_path_and_missing_counts(self):
        e = adapt(media_path=r"data\media\FacebookAds_111.mp4")
        self.assertEqual(e["content_type"], "text_video")
        self.assertEqual(e["media_items"], [{"type": "video", "path": "data/media/FacebookAds_111.mp4"}])
        self.assertEqual(e["source_post_id"], "111")
        for k in ("like_count", "comment_count", "share_count"):
            self.assertNotIn(k, e)  # None -> bỏ khóa, không ghi null

    def test_image_post_counts_from_string_and_int(self):
        e = adapt(post_id="facebook:222", media_path="data/media/Facebook_222.jpg", likes="0", comments=5, shares="None")
        self.assertEqual((e["content_type"], e["like_count"], e["comment_count"]), ("text_image", 0, 5))
        self.assertNotIn("share_count", e)

    def test_text_only(self):
        e = adapt(media_path="None")
        self.assertEqual((e["content_type"], e["media_items"]), ("text", []))

    def test_no_label_or_extra_fields_leak(self):
        e = adapt(media_path="data/media/a.jpg")
        for k in (*LABELS, "search_keyword", "product_category", "media_path", "likes"):
            self.assertNotIn(k, e)

    def test_media_uri_prefix(self):
        e = to_post_event({"post_id": "facebook:1", "post_text": "x", "media_path": r"data\media\a.mp4"},
                          **ENVELOPE, media_uri_prefix="s3://posts-media/")
        self.assertEqual(e["media_items"][0]["path"], "s3://posts-media/a.mp4")

    def test_bad_rows_raise(self):
        for row in ({"post_id": "a:1", "post_text": "  "}, {"post_id": "a:1", "post_text": "x", "media_path": "a.pdf"}):
            with self.assertRaises(ValueError):
                to_post_event(row, **ENVELOPE)

    def test_edge_cases_date_uri_prefix_and_source_id(self):
        e = to_post_event(
            {
                "post_id": "facebook:",
                "post_text": "Sản phẩm bảo vệ sức khỏe",
                "post_date": "2025-01-02",
                "crawled_at": "2026-12-06T01:00:00",
                "post_url": "/posts/1",
                "publisher_url": "not-a-url",
                "media_path": r"data\media\a.jpg",
            },
            **ENVELOPE,
            media_uri_prefix="s3://posts-media",
        )
        errors = [err.message for err in Draft7Validator(SCHEMA, format_checker=FORMAT_CHECKER).iter_errors(e)]
        self.assertEqual(errors, [])
        self.assertNotIn("source_post_id", e)
        self.assertNotIn("post_date", e)
        self.assertNotIn("crawled_at", e)
        self.assertNotIn("post_url", e)
        self.assertNotIn("publisher_url", e)
        self.assertEqual(e["media_items"], [{"type": "image", "path": "s3://posts-media/a.jpg"}])


if __name__ == "__main__":
    unittest.main()
