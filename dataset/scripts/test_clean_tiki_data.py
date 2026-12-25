"""Unit and pipeline-compatibility tests for Tiki data cleaning and metadata merge."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
for entry in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import clean_tiki_data as cleaner  # noqa: E402
from adapter.post_event import to_post_event  # noqa: E402
from streaming.schema import ParsedRecord, parse_record  # noqa: E402


class CleanTikiDataTests(unittest.TestCase):
    def test_clean_ocr_removes_banners_and_garbled_while_protecting_claims(self):
        raw_ocr = "\n".join([
            "TIKITRADING",
            "GOLD",
            "TỐI ĐA 200K",
            "cho đơn hàng từ 129K",
            "VOUCHER Kế ĐẾN",
            "Số lượng quà tặng có hạn Quà tặng hiển thị trong giỏ hàng",
            "O",
            "NB",
            "HGGc4m ngincxkhieiching ndgiving",
            "Khuawkkyhhaph 0TwtNU0.NHN HANG Ttatathtinkatin",
            "977927I71K",
            "Hỗ trợ phòng ngừa bệnh ung thư đại tràng",
            "100% tự nhiên",
            "số: 10045/2019/ĐKSP",
            "GMP WHO",
            "SPF 50+ PA++++",
            "ce",
            "Cải thiện hệ tiêu hoá",
            "cải thiện hệ tiêu hóa",
        ])
        cleaned, stats = cleaner.clean_ocr_text(raw_ocr)
        lines = cleaned.splitlines()

        self.assertNotIn("TIKITRADING", lines)
        self.assertNotIn("GOLD", lines)
        self.assertNotIn("TỐI ĐA 200K", lines)
        self.assertNotIn("cho đơn hàng từ 129K", lines)
        self.assertNotIn("VOUCHER Kế ĐẾN", lines)
        self.assertNotIn("O", lines)
        self.assertNotIn("NB", lines)
        self.assertNotIn("HGGc4m ngincxkhieiching ndgiving", lines)
        self.assertNotIn("Khuawkkyhhaph 0TwtNU0.NHN HANG Ttatathtinkatin", lines)
        self.assertNotIn("977927I71K", lines)

        self.assertIn("Hỗ trợ phòng ngừa bệnh ung thư đại tràng", lines)
        self.assertIn("100% tự nhiên", lines)
        self.assertIn("số: 10045/2019/ĐKSP", lines)
        self.assertIn("GMP WHO", lines)
        self.assertIn("SPF 50+ PA++++", lines)
        self.assertIn("ce", lines)
        self.assertEqual(stats["removed_duplicate"], 1)

    def test_cross_channel_merge_deduplicates_video_and_gallery(self):
        merged, cross_dups = cleaner.merge_ocr_channels(
            "Máy xông khí dung\nBảo hành 2 năm",
            "Độ ồn thấp dưới 50dB\nBảo hành 2 năm!",
            "Máy xông khí dung\nDùng cho trẻ em và người lớn",
        )
        self.assertEqual(cross_dups, 2)
        self.assertEqual(
            merged.splitlines(),
            ["Máy xông khí dung", "Bảo hành 2 năm", "Độ ồn thấp dưới 50dB", "Dùng cho trẻ em và người lớn"],
        )

    def test_anonymize_preserves_dksp_and_prices_while_masking_pii(self):
        text = "Số: 10045/2019/ĐKSP\nGiá 1.199.000đ\nHotline: 0888938698\nEmail: test@example.vn\nhttps://zalo.me/g/abc"
        masked, counts = cleaner.anonymize_text(text)
        self.assertIn("10045/2019/ĐKSP", masked)
        self.assertIn("1.199.000đ", masked)
        self.assertIn("[SĐT]", masked)
        self.assertIn("[EMAIL]", masked)
        self.assertIn("[ZALO]", masked)
        self.assertEqual(counts, {"[SĐT]": 1, "[EMAIL]": 1, "[ZALO]": 1})

    def test_end_to_end_clean_and_merge_with_spark_and_adapter_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            posts_path = root / "tiki_posts.jsonl"
            events_path = root / "tiki_events.jsonl"
            ocr_dir = root / "ocr"
            out_dir = root / "cleaned"
            ocr_dir.mkdir()

            post1_clean = {
                "post_id": "tiki:100.101",
                "platform": "tiki",
                "post_date": None,
                "post_text": "Viên uống hỗ trợ đại tràng\r\nLiên hệ 0988123456",
                "media_path": ["tiki_posts_artifacts/tiki/100.101/image_01.jpg", "https://sand.tikicdn.com/v.mp4"],
                "post_url": "https://tiki.vn/product-p100.html?spid=101",
                "comments": None,
                "likes": None,
                "shares": None,
                "product_category": "tieu_hoa",
                "claim_text": None,
                "claim_type": None,
                "evidence_url": None,
                "evidence_excerpt": None,
                "label": None,
                "annotator": None,
                "annotation_reason": None,
                "review_status": "unreviewed",
            }
            post2 = {**post1_clean, "post_id": "tiki:100.102", "media_path": None}

            ev1 = {
                "post": post1_clean,
                "provenance": {
                    "domain": "dietary_supplements",
                    "keyword": "men vi sinh",
                    "tiki_category_id": "2322",
                    "source_mode": "api_search",
                    "collected_at": "2026-11-29T15:10:17+00:00",
                },
                "product_metadata": {
                    "product_id": "100",
                    "spid": "101",
                    "sku": "SKU-1",
                    "title": "Viên uống hỗ trợ đại tràng",
                    "short_description": "Hỗ trợ tiêu hóa",
                    "price": 250000,
                    "brand": {"id": 1, "name": "Ngọc Linh"},
                    "seller": {"id": 9, "name": "Shop Chính Hãng", "link": "https://tiki.vn/cua-hang/shop"},
                    "breadcrumbs": [{"name": "Sức khỏe", "category_id": 1520}],
                    "specifications": [{"name": "Content", "attributes": [{"code": "origin", "name": "Xuất xứ", "value": "<p>Việt Nam</p>"}]}],
                },
            }
            ev2 = {**ev1, "post": post2}

            ocr1 = {
                "post_id": "tiki:100.101",
                "stable_id": "100.101",
                "domain": "dietary_supplements",
                "gallery_ocr_text": "TIKITRADING\nSố: 10045/2019/ĐKSP\nGMP WHO",
                "description_ocr_text": "HGGc4m ngincxkhieiching\nHỗ trợ tiêu hóa",
                "video_ocr_text": "GMP WHO\nHotline 0988123456",
                "combined_media_ocr_text": "TIKITRADING\nSố: 10045/2019/ĐKSP\nGMP WHO\nHGGc4m ngincxkhieiching\nHỗ trợ tiêu hóa",
                "quality_stats": {"image_count": 3},
                "title": "Viên uống hỗ trợ đại tràng",
                "post_url": post1_clean["post_url"],
            }
            ocr2 = {**ocr1, "post_id": "tiki:100.102", "stable_id": "100.102"}

            # Encode with surrogate escape literal in JSON string to match crawler/API data
            posts_bytes = (
                json.dumps({**post1_clean, "post_text": "Viên uống__SURR__ hỗ trợ đại tràng\r\nLiên hệ 0988123456"}, ensure_ascii=False)
                .replace("__SURR__", r"\ud800")
                + "\n"
                + json.dumps(post2, ensure_ascii=False)
                + "\n"
            ).encode("utf-8")
            posts_path.write_bytes(posts_bytes)
            events_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in (ev1, ev2)) + "\n", encoding="utf-8")
            (ocr_dir / "ocr_aggregated.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in (ocr1, ocr2)) + "\n", encoding="utf-8")

            report = cleaner.clean_and_merge(
                posts_path=posts_path,
                events_path=events_path,
                ocr_dir=ocr_dir,
                out_dir=out_dir,
            )

            self.assertEqual(report["output_counts"]["merged"], 2)
            self.assertEqual(report["output_counts"]["dedup"], 1)
            self.assertEqual(report["output_counts"]["duplicates_flagged"], 1)

            merged_rows = [json.loads(l) for l in (out_dir / "tiki_cleaned_merged.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(merged_rows[0]["metadata"]["specs_flat"]["Xuất xứ"], "Việt Nam")
            self.assertEqual(merged_rows[0]["metadata"]["brand_name"], "Ngọc Linh")
            self.assertEqual(merged_rows[0]["regulatory_hints"]["dksp_numbers"], ["10045/2019/ĐKSP"])
            self.assertEqual(merged_rows[0]["media_path"], "tiki_posts_artifacts/tiki/100.101/image_01.jpg")
            self.assertIsNone(merged_rows[1]["media_path"])
            self.assertTrue(merged_rows[1]["is_duplicate_text"])
            self.assertEqual(merged_rows[1]["duplicate_of"], "tiki:100.101")

            # Verify Spark schema parser and Data Adapter v0.2.0 accept all merged rows cleanly.
            for idx, row in enumerate(merged_rows):
                parsed = parse_record(json.dumps(row, ensure_ascii=False))
                self.assertIsInstance(parsed, ParsedRecord)
                ev = to_post_event(
                    row,
                    event_id=f"ev-{idx}",
                    replay_run_id="run-clean",
                    ingested_at="2026-12-17T00:00:00Z",
                    media_uri_prefix="s3://posts-media/",
                )
                self.assertNotIn("ocr_text", ev)
                self.assertNotIn("metadata", ev)

            anon_rows = [json.loads(l) for l in (out_dir / "tiki_cleaned_dedup_anon.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(anon_rows), 1)
            self.assertIn("[SĐT]", anon_rows[0]["post_text"])
            self.assertIn("[SĐT]", anon_rows[0]["ocr_text"])
            self.assertIn("10045/2019/ĐKSP", anon_rows[0]["ocr_text"])


if __name__ == "__main__":
    unittest.main()
