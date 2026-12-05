import json
import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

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


class ParserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.feed_record, cls.ad_record, cls.youtube_record = crawler_fixtures()

    def test_parses_youtube_fixture(self):
        result = parse_record(json.dumps(self.youtube_record, ensure_ascii=False))
        self.assertIsInstance(result, ParsedRecord)
        self.assertEqual(result.data, self.youtube_record)
        self.assertEqual(result.data["post_id"], "youtube:a")
        self.assertEqual(result.data["post_date"], "2025-01-02")
        self.assertEqual(result.data["post_text"], "Review xương khớp\nLink mua hàng")
        self.assertIsNone(result.data["media_path"])

    def test_preserves_feed_fixture_as_written(self):
        raw_json = json.dumps(self.feed_record, ensure_ascii=False) + "\n"
        parsed = parse_record(raw_json.encode("utf-8"))

        self.assertIsInstance(parsed, ParsedRecord)
        self.assertEqual(parsed.raw_json, raw_json.encode("utf-8"))
        self.assertEqual(parsed.data, self.feed_record)
        self.assertEqual(len(parsed.data), 18)
        self.assertEqual(parsed.data["post_text"], "Viên uống giảm cân cấp tốc")
        self.assertEqual(parsed.data["post_date"], "2026-10-29T20:15:01+00:00")
        self.assertEqual(parsed.data["likes"], 1895)
        self.assertIsNone(parsed.data["media_path"])
        self.assertIsNone(parsed.data["label"])
        self.assertNotIn("search_keyword", parsed.data)

    def test_preserves_ad_library_fixture_with_writer_search_keyword(self):
        record = {**self.ad_record, "search_keyword": "xương khớp"}
        raw_json = json.dumps(record, ensure_ascii=False) + "\n"
        parsed = parse_record(raw_json)

        self.assertIsInstance(parsed, ParsedRecord)
        self.assertEqual(parsed.raw_json, raw_json)
        self.assertEqual(parsed.data, record)
        self.assertEqual(parsed.data["post_text"], "Pharma360\nViên uống bổ xương khớp")
        self.assertIsNone(parsed.data["likes"])

    def test_preserves_date_only_path_zero_and_additional_metadata(self):
        record = {
            **self.ad_record,
            "post_date": "2025-01-02",
            "post_text": "",
            "media_path": "data/media/TikTok_123.mp4",
            "likes": 0,
            "label": {"status": "reviewed"},
            "extra": {"tags": ["gốc", None]},
        }
        parsed = parse_record(json.dumps(record, ensure_ascii=False))

        self.assertIsInstance(parsed, ParsedRecord)
        self.assertEqual(parsed.data, record)

    def test_reports_malformed_and_non_object_records(self):
        for raw_json, reason in (
            (b"\xff\n", "invalid_utf8"),
            ('{"post_id":\n', "malformed_json"),
            ("\n", "malformed_json"),
            ('{"likes":NaN}', "malformed_json"),
            ("[]", "expected_json_object"),
            ("null", "expected_json_object"),
        ):
            with self.subTest(raw_json=raw_json):
                self.assertEqual(parse_record(raw_json), InvalidRecord(raw_json, reason))

    def test_reports_missing_and_invalid_crawler_fields(self):
        cases = (
            ({"post_text": "text"}, "missing_required_field", "post_id"),
            ({"post_id": "facebook:1"}, "missing_required_field", "post_text"),
            ({**self.feed_record, "post_id": None}, "invalid_field_type", "post_id"),
            ({**self.feed_record, "post_id": " "}, "blank_post_id", "post_id"),
            ({**self.feed_record, "post_text": []}, "invalid_field_type", "post_text"),
            ({**self.feed_record, "likes": True}, "invalid_field_type", "likes"),
            ({**self.ad_record, "search_keyword": 5}, "invalid_field_type", "search_keyword"),
        )
        for record, reason, field in cases:
            with self.subTest(reason=reason, field=field):
                raw_json = json.dumps(record)
                self.assertEqual(parse_record(raw_json), InvalidRecord(raw_json, reason, field))

    def test_split_continues_after_an_invalid_line(self):
        feed = json.dumps(self.feed_record, ensure_ascii=False) + "\n"
        ad = json.dumps(self.ad_record, ensure_ascii=False) + "\n"
        bad = '{ "post_id": null, "post_text": "sample" }\n'

        valid, invalid = split_records(iter([feed, bad, ad]))

        self.assertEqual([record.data for record in valid], [self.feed_record, self.ad_record])
        self.assertEqual(invalid, [InvalidRecord(bad, "invalid_field_type", "post_id")])

    def test_escaped_surrogate_is_quarantined_without_dropping_raw_bytes(self):
        bad = br'{"post_id":"facebook:demo","post_text":"\ud800"}'
        self.assertEqual(parse_record(bad), InvalidRecord(bad, "invalid_unicode", "post_text"))
        valid = br'{"post_id":"facebook:demo","post_text":"\ud83d\ude03"}'
        self.assertEqual(parse_record(valid).data["post_text"], "😃")
