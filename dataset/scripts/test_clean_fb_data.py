"""Unit and integration tests for Facebook OCR dataset cleaning and posts-anchored merge."""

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

import clean_fb_data as fb_cleaner  # noqa: E402
from adapter.post_event import to_post_event  # noqa: E402
from streaming.schema import ParsedRecord, parse_record  # noqa: E402


class CleanFBDataTests(unittest.TestCase):
    def test_normalize_fb_post_id(self):
        self.assertEqual(
            fb_cleaner.normalize_fb_post_id("FacebookAds_1000445206108558"),
            ("facebookads:1000445206108558", "facebookads", "1000445206108558"),
        )
        self.assertEqual(
            fb_cleaner.normalize_fb_post_id("Facebook_1467660295509376"),
            ("facebook:1467660295509376", "facebook", "1467660295509376"),
        )
        self.assertEqual(
            fb_cleaner.normalize_fb_post_id("facebookads:999"),
            ("facebookads:999", "facebookads", "999"),
        )

    def test_clean_fb_ocr_removes_noise_and_preserves_claims(self):
        raw = "\n".join([
            "Được tài trợ",
            "Tìm hiểu thêm",
            "A",
            "20",
            "mocp amop",
            "oP mop",
            "Rmgp",
            "Mmrop rrog",
            "GIẢI PHÁP ĐIỀU TRỊ ĐAU NHỨC XƯƠNG KHỚP",
            "THOÁT VỊ ĐĨA ĐỆM",
            "Hạ huyết áp",
            "Giảm mỡ máu",
            "TOP 10 BÁC SĨ SẢN PHỤ KHOA KHUYÊN DÙNG",
            "SỐ 1 HÀ NỘI",
            "CHỈ 45 PHÚT HẾT NHĂN",
            "100%",
            "Hơn 5000 khách hàng đã điều trị thành công",
        ])
        cleaned, stats = fb_cleaner.clean_fb_ocr_text(raw)
        lines = cleaned.splitlines()

        for noise in ("Được tài trợ", "Tìm hiểu thêm", "A", "20", "mocp amop", "oP mop", "Rmgp", "Mmrop rrog"):
            self.assertNotIn(noise, lines)

        for claim in (
            "GIẢI PHÁP ĐIỀU TRỊ ĐAU NHỨC XƯƠNG KHỚP",
            "THOÁT VỊ ĐĨA ĐỆM",
            "Hạ huyết áp",
            "Giảm mỡ máu",
            "TOP 10 BÁC SĨ SẢN PHỤ KHOA KHUYÊN DÙNG",
            "SỐ 1 HÀ NỘI",
            "CHỈ 45 PHÚT HẾT NHĂN",
            "100%",
            "Hơn 5000 khách hàng đã điều trị thành công",
        ):
            self.assertIn(claim, lines)
        self.assertEqual(stats["removed_ui"], 2)

    def test_ocr_only_mode_dedup_and_pii(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ocr_dir = root / "data_fb"
            out_dir = root / "cleaned"
            ocr_dir.mkdir()

            rows = [
                {
                    "post_id": "FacebookAds_111",
                    "stable_id": "FacebookAds_111",
                    "domain": None,
                    "gallery_ocr_text": "",
                    "description_ocr_text": "",
                    "video_ocr_text": "TRÀ HOA HÒE\nHạ huyết áp\nHotline: 0982.554.286\nSố: 10045/2019/ĐKSP",
                    "combined_media_ocr_text": "TRÀ HOA HÒE\nHạ huyết áp\nHotline: 0982.554.286\nSố: 10045/2019/ĐKSP",
                    "quality_stats": {"image_count": 0, "video_frame_count": 30},
                },
                {
                    "post_id": "FacebookAds_222",
                    "stable_id": "FacebookAds_222",
                    "domain": None,
                    "gallery_ocr_text": "",
                    "description_ocr_text": "",
                    "video_ocr_text": "TRÀ HOA HÒE\nHạ huyết áp\nHotline: 0982.554.286\nSố: 10045/2019/ĐKSP",
                    "combined_media_ocr_text": "TRÀ HOA HÒE\nHạ huyết áp\nHotline: 0982.554.286\nSố: 10045/2019/ĐKSP",
                    "quality_stats": {"image_count": 0, "video_frame_count": 30},
                },
                {
                    "post_id": "Facebook_333",
                    "stable_id": "Facebook_333",
                    "domain": None,
                    "gallery_ocr_text": "A\nO",
                    "description_ocr_text": "",
                    "video_ocr_text": "",
                    "combined_media_ocr_text": "A\nO",
                    "quality_stats": {"image_count": 1, "video_frame_count": 0},
                },
            ]
            (ocr_dir / "ocr_aggregated.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                encoding="utf-8",
            )

            report = fb_cleaner.clean_fb_dataset(ocr_dir=ocr_dir, out_dir=out_dir)
            self.assertEqual(report["mode"], "ocr_only")
            self.assertEqual(report["output_counts"]["cleaned_all"], 3)
            self.assertEqual(report["output_counts"]["empty_ocr_rows"], 1)
            self.assertEqual(report["output_counts"]["duplicate_ocr_rows"], 1)
            self.assertEqual(report["output_counts"]["dedup_non_empty"], 1)

    def test_posts_anchored_left_join_scope_rescue_dedup_and_pipeline_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ocr_dir = root / "data_fb"
            out_dir = root / "cleaned"
            ocr_dir.mkdir()

            ocr_rows = [
                {
                    "post_id": "FacebookAds_111",
                    "stable_id": "FacebookAds_111",
                    "domain": None,
                    "gallery_ocr_text": "",
                    "description_ocr_text": "",
                    "video_ocr_text": "TRÀ HOA HÒE\nHạ huyết áp\nHotline: 0982.554.286\nSố: 10045/2019/ĐKSP",
                    "combined_media_ocr_text": "TRÀ HOA HÒE\nHạ huyết áp\nHotline: 0982.554.286\nSố: 10045/2019/ĐKSP",
                    "quality_stats": {"image_count": 0, "video_frame_count": 30},
                },
                {
                    "post_id": "FacebookAds_222",
                    "stable_id": "FacebookAds_222",
                    "domain": None,
                    "gallery_ocr_text": "Viên uống hỗ trợ xương khớp giảm đau khớp gối hiệu quả cao",
                    "description_ocr_text": "",
                    "video_ocr_text": "",
                    "combined_media_ocr_text": "Viên uống hỗ trợ xương khớp giảm đau khớp gối hiệu quả cao",
                    "quality_stats": {"image_count": 1, "video_frame_count": 0},
                },
                {
                    "post_id": "Facebook_999",
                    "stable_id": "Facebook_999",
                    "domain": None,
                    "gallery_ocr_text": "Orphan OCR post",
                    "description_ocr_text": "",
                    "video_ocr_text": "",
                    "combined_media_ocr_text": "Orphan OCR post",
                    "quality_stats": {"image_count": 1, "video_frame_count": 0},
                },
            ]
            (ocr_dir / "ocr_aggregated.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in ocr_rows) + "\n",
                encoding="utf-8",
            )

            base_post = {
                "post_date": "2026-11-02T07:02:34+00:00",
                "post_url": "https://www.facebook.com/ads/library/?id=1",
                "comments": None,
                "likes": None,
                "shares": None,
                "product_category": "khac",
                "claim_text": None,
                "claim_type": None,
                "evidence_url": None,
                "evidence_excerpt": None,
                "label": None,
                "annotator": None,
                "annotation_reason": None,
                "review_status": "unreviewed",
                "search_keyword": "huyết áp",
            }
            posts = [
                # 1. In-scope matched OCR
                {
                    **base_post,
                    "post_id": "facebookads:111",
                    "platform": "facebookads",
                    "post_text": "Trà hoa hòe hỗ trợ hạ huyết áp nhanh chóng liên hệ 0982554286",
                    "media_path": r"data\media\FacebookAds_111.mp4",
                },
                # 2. Exact duplicate of #1
                {
                    **base_post,
                    "post_id": "facebookads:112",
                    "platform": "facebookads",
                    "post_text": "Trà hoa hòe hỗ trợ hạ huyết áp nhanh chóng liên hệ 0982554286",
                    "media_path": None,
                },
                # 3. Empty caption rescued by OCR
                {
                    **base_post,
                    "post_id": "facebookads:222",
                    "platform": "facebookads",
                    "post_text": "",
                    "media_path": r"data\media\FacebookAds_222.jpg",
                },
                # 4. Text-only in-scope post (no OCR)
                {
                    **base_post,
                    "post_id": "facebook:333",
                    "platform": "facebook",
                    "post_text": "Kem chống nắng dưỡng trắng da bảo vệ tia UV hiệu quả mỗi ngày",
                    "media_path": None,
                },
                # 5. Broken ad template rejected
                {
                    **base_post,
                    "post_id": "facebookads:444",
                    "platform": "facebookads",
                    "post_text": "Mua ngay {{product.name}} với giá ưu đãi đặc biệt",
                    "media_path": None,
                },
            ]
            posts_path = root / "posts.jsonl"
            posts_path.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in posts) + "\n", encoding="utf-8")

            report = fb_cleaner.clean_fb_dataset(ocr_dir=ocr_dir, out_dir=out_dir, posts_path=posts_path)
            self.assertEqual(report["mode"], "posts_anchored_merge")
            self.assertEqual(report["input_counts"]["posts_total"], 5)
            self.assertEqual(report["input_counts"]["posts_matched_ocr"], 2)
            self.assertEqual(report["input_counts"]["orphan_ocr_count"], 1)
            self.assertEqual(report["input_counts"]["orphan_ocr_sample_ids"], ["facebook:999"])
            self.assertEqual(report["output_counts"]["merged_all"], 5)
            self.assertEqual(report["output_counts"]["in_scope_total"], 4)
            self.assertEqual(report["output_counts"]["scoped_dedup"], 3)
            self.assertEqual(report["output_counts"]["rejected"], 1)
            self.assertEqual(report["scope_summary"]["statuses"], {"in_scope": 3, "rescued_by_ocr": 1, "rejected": 1})
            self.assertEqual(report["scope_summary"]["reject_reasons"], {"mau_quang_cao_hong": 1})

            merged = [json.loads(l) for l in (out_dir / "fb_cleaned_merged.jsonl").read_text(encoding="utf-8").splitlines()]
            for row in merged:
                self.assertIsInstance(parse_record(json.dumps(row, ensure_ascii=False)), ParsedRecord)

            scoped = [json.loads(l) for l in (out_dir / "fb_cleaned_scoped_dedup.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["post_id"] for r in scoped], ["facebookads:111", "facebookads:222", "facebook:333"])
            self.assertEqual(scoped[0]["product_category"], "tim_mach_tieu_duong")
            self.assertEqual(scoped[1]["product_category"], "xuong_khop")
            self.assertEqual(scoped[2]["product_category"], "lam_dep")

            for idx, row in enumerate(scoped):
                if row["post_text"].strip():
                    ev = to_post_event(
                        row,
                        event_id=f"ev-{idx}",
                        replay_run_id="run-fb",
                        ingested_at="2026-12-17T00:00:00Z",
                        media_uri_prefix="s3://posts-media/",
                    )
                    self.assertNotIn("ocr_text", ev)

            anon = [json.loads(l) for l in (out_dir / "fb_cleaned_scoped_dedup_anon.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertIn("[SĐT]", anon[0]["post_text"])
            self.assertIn("[SĐT]", anon[0]["ocr_text"])
            self.assertIn("10045/2019/ĐKSP", anon[0]["ocr_text"])


if __name__ == "__main__":
    unittest.main()
