import json
import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from adapter.post_event import to_post_event
from streaming.schema import InvalidRecord, ParsedRecord, parse_record, split_records


CRAWLER_DIR = Path(__file__).resolve().parents[2] / "crawler"


def crawler_fixtures():
    with patch.object(sys, "path", [str(CRAWLER_DIR), *sys.path]):
        feed = runpy.run_path(str(CRAWLER_DIR / "test_fb_feed.py"))
        ads = runpy.run_path(str(CRAWLER_DIR / "test_ad_library.py"))
    to_record = feed["to_record"]
    # Metadata from crawler/test_crawl_posts.py::test_youtube_keeps_title_and_desc.
    youtube = to_record({
        "id": "a", "extractor_key": "Youtube", "title": "Review xương khớp",
        "description": "Link mua hàng", "upload_date": "20250102",
        "requested_downloads": [{"filepath": "khong_ton_tai.NA"}],
    })
    return (
        to_record(feed["story_to_info"](feed["STORY"])),
        to_record(ads["ad_to_info"](ads["IMAGE_AD"])),
        youtube,
    )


def to_event(row, number=1):
    """Post Event v0.2.0 exactly as the Replay Producer publishes it with --adapt."""
    return to_post_event(row, event_id=f"event-{number}", replay_run_id="run-test",
                         ingested_at="2026-12-17T00:00:00Z")


def event_fixtures():
    return tuple(to_event(row, number) for number, row in enumerate(crawler_fixtures(), 1))


class ParserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.feed_event, cls.ad_event, cls.youtube_event = event_fixtures()

    def test_parses_adapted_crawler_fixtures(self):
        for event in (self.feed_event, self.ad_event, self.youtube_event):
            raw_json = json.dumps(event, ensure_ascii=False) + "\n"
            with self.subTest(post_id=event["post_id"]):
                parsed = parse_record(raw_json.encode("utf-8"))
                self.assertIsInstance(parsed, ParsedRecord)
                self.assertEqual(parsed.raw_json, raw_json.encode("utf-8"))
                self.assertEqual(parsed.data, event)
        self.assertEqual(self.feed_event["post_text"], "Viên uống giảm cân cấp tốc")
        self.assertEqual(self.feed_event["like_count"], 1895)
        self.assertEqual((self.youtube_event["content_type"], self.youtube_event["media_items"]), ("text", []))

    def test_accepts_media_in_every_content_type(self):
        image, video = {"type": "image", "path": "s3://posts-media/a.jpg"}, {"type": "video", "path": "b.mp4"}
        for content_type, media in (("text_image", [image, image]), ("text_video", [video]),
                                    ("text_image_video", [video, image])):
            with self.subTest(content_type=content_type):
                event = {**self.feed_event, "content_type": content_type, "media_items": media}
                self.assertIsInstance(parse_record(json.dumps(event)), ParsedRecord)

    def test_ignores_unknown_extension_fields(self):
        event = {**self.feed_event, "x_source": {"tags": ["gốc", None]}}
        self.assertEqual(parse_record(json.dumps(event, ensure_ascii=False)).data, event)

    def test_reports_malformed_and_non_object_records(self):
        for raw_json, reason in (
            (b"\xff\n", "invalid_utf8"),
            ('{"post_id":\n', "malformed_json"),
            ("\n", "malformed_json"),
            ('{"like_count":NaN}', "malformed_json"),
            ("[]", "expected_json_object"),
            ("null", "expected_json_object"),
        ):
            with self.subTest(raw_json=raw_json):
                self.assertEqual(parse_record(raw_json), InvalidRecord(raw_json, reason))

    def test_reports_contract_violations(self):
        event = self.feed_event
        without_id = {key: value for key, value in event.items() if key != "event_id"}
        image = {"type": "image", "path": "a.jpg"}
        cases = (
            ({**event, "label": None}, "forbidden_field", "label"),
            ({**event, "media_paths": []}, "forbidden_field", "media_paths"),
            (without_id, "missing_required_field", "event_id"),
            ({**event, "post_id": None}, "invalid_field_type", "post_id"),
            ({**event, "post_text": ""}, "invalid_field_value", "post_text"),
            ({**event, "like_count": True}, "invalid_field_type", "like_count"),
            ({**event, "like_count": -1}, "invalid_field_value", "like_count"),
            ({**event, "platform": None}, "invalid_field_type", "platform"),
            ({**event, "schema_version": "0.1.0"}, "unsupported_schema_version", "schema_version"),
            ({**event, "post_id": " "}, "blank_post_id", "post_id"),
            ({**event, "media_items": [{"type": "audio", "path": "a.mp3"}]}, "invalid_media_item", "media_items"),
            ({**event, "media_items": [{**image, "extra": 1}]}, "invalid_media_item", "media_items"),
            ({**event, "media_items": [image]}, "content_type_mismatch", "content_type"),
            ({**event, "content_type": "text_video", "media_items": [image]}, "content_type_mismatch", "content_type"),
        )
        for record, reason, field in cases:
            with self.subTest(reason=reason, field=field):
                raw_json = json.dumps(record)
                self.assertEqual(parse_record(raw_json), InvalidRecord(raw_json, reason, field))

    def test_split_continues_after_an_invalid_line(self):
        feed = json.dumps(self.feed_event, ensure_ascii=False) + "\n"
        ad = json.dumps(self.ad_event, ensure_ascii=False) + "\n"
        bad = json.dumps({**self.feed_event, "post_id": None}) + "\n"

        valid, invalid = split_records(iter([feed, bad, ad]))

        self.assertEqual([record.data for record in valid], [self.feed_event, self.ad_event])
        self.assertEqual(invalid, [InvalidRecord(bad, "invalid_field_type", "post_id")])

    def test_escaped_surrogate_is_quarantined_without_dropping_raw_bytes(self):
        def raw(text):
            return json.dumps({**self.feed_event, "post_text": "@"}).replace('"@"', text).encode()

        bad = raw(r'"\ud800"')
        self.assertEqual(parse_record(bad), InvalidRecord(bad, "invalid_unicode", "post_text"))
        self.assertEqual(parse_record(raw(r'"😃"')).data["post_text"], "😃")
        media = json.dumps({**self.feed_event, "content_type": "text_image",
                            "media_items": [{"type": "image", "path": "@"}]}).replace('"@"', r'"\ud800"').encode()
        self.assertEqual(parse_record(media), InvalidRecord(media, "invalid_unicode", "media_items"))
