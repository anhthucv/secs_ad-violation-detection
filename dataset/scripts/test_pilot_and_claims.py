"""Unit tests for pilot 100 stratified sampling and Stage 3 atomic claim decomposition."""

from __future__ import annotations

import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.stage3.claim_decomposer import decompose_claims, run_batch  # noqa: E402
from dataset.scripts.sample_pilot_100 import sample_pilot_dataset  # noqa: E402
from streaming.dictionary import file_payload, parse_snapshot  # noqa: E402


class PilotAndClaimTests(unittest.TestCase):
    def setUp(self):
        self.dict_path = REPO_ROOT / "streaming/dictionaries/dictionary-v1.json"
        self.snapshot = parse_snapshot(file_payload(self.dict_path))

    def test_sample_pilot_dataset_exact_70_30_split_and_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fb_path = root / "fb.jsonl"
            tiki_path = root / "tiki.jsonl"

            fb_rows = []
            for idx in range(40):
                cat = ["xuong_khop", "lam_dep", "mien_dich", "thuoc"][idx % 4]
                txt = (
                    f"Viên uống {cat} số {idx} hỗ trợ chữa khỏi đau nhức xương khớp nhanh chóng."
                    if idx % 2 == 0
                    else f"Sản phẩm chăm sóc sức khỏe mẫu {idx} dùng hằng ngày cho gia đình."
                )
                fb_rows.append(
                    {
                        "post_id": f"facebookads:{100 + idx}",
                        "platform": "facebookads",
                        "product_category": cat,
                        "post_text": txt,
                        "ocr_text": "Hàng chính hãng 100%" if idx % 3 == 0 else "",
                        "media_path": rf"data\media\FacebookAds_{100 + idx}.jpg",
                    }
                )
            tiki_rows = []
            for idx in range(25):
                dom = ["healthcare", "cosmetics", "dietary_supplements", "pharmaceuticals"][idx % 4]
                tiki_rows.append(
                    {
                        "post_id": f"tiki:{200 + idx}.{300 + idx}",
                        "platform": "tiki",
                        "domain": dom,
                        "product_category": "khac",
                        "post_text": f"Sản phẩm Tiki {dom} mẫu {idx} bổ sung Vitamin C và kẽm giúp tăng đề kháng.",
                        "ocr_text": "Đạt chuẩn GMP WHO",
                        "media_path": f"media/Tiki_{200 + idx}_{300 + idx}_01.jpg",
                    }
                )

            fb_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in fb_rows) + "\n", encoding="utf-8")
            tiki_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in tiki_rows) + "\n", encoding="utf-8")

            out1 = root / "pilot1"
            out2 = root / "pilot2"
            s1 = sample_pilot_dataset(
                fb_path=fb_path, tiki_path=tiki_path, dictionary_path=self.dict_path,
                out_dir=out1, n_fb=14, n_tiki=6, seed=42,
            )
            s2 = sample_pilot_dataset(
                fb_path=fb_path, tiki_path=tiki_path, dictionary_path=self.dict_path,
                out_dir=out2, n_fb=14, n_tiki=6, seed=42,
            )
            self.assertEqual(s1["total_selected"], 20)
            self.assertEqual(s1["by_source_group"], {"facebook": 14, "tiki": 6})
            ids1 = json.loads((out1 / "pilot_100_ids.json").read_text(encoding="utf-8"))
            ids2 = json.loads((out2 / "pilot_100_ids.json").read_text(encoding="utf-8"))
            self.assertEqual(len(ids1), 20)
            self.assertEqual(len(set(ids1)), 20)
            self.assertEqual(ids1, ids2)

    def test_rule_claim_decomposer_splits_filters_noise_and_deduplicates(self):
        post_text = (
            "💥 Viên uống khớp ABC chữa khỏi hoàn toàn thoái hóa khớp sau 7 ngày.\n"
            "✅ Bổ sung Glucosamine 1500mg và Collagen type II cho sụn khớp.\n"
            "👉 Freeship toàn quốc, inbox ngay 0988123456 giá chỉ 299k!"
        )
        ocr_text = (
            "Viên uống khớp ABC chữa khỏi hoàn toàn thoái hóa khớp sau 7 ngày\n"
            "Bác sĩ bệnh viện khuyên dùng, đạt chuẩn FDA Hoa Kỳ\n"
            "Thực phẩm này không phải là thuốc, không có tác dụng thay thế thuốc chữa bệnh"
        )
        claims = decompose_claims(post_text, ocr_text, snapshot=self.snapshot, backend="rule", max_claims=8)
        self.assertGreaterEqual(len(claims), 3)
        texts = [c["claim_text"] for c in claims]
        # Sales boilerplate must be dropped
        self.assertFalse(any("0988123456" in t or "Freeship" in t for t in texts))
        # Exact/near duplicate between post_text and ocr_text must be collapsed once
        self.assertEqual(sum("chữa khỏi hoàn toàn thoái hóa khớp" in t for t in texts), 1)
        types = {c["claim_type"] for c in claims}
        self.assertIn("medical_treatment", types)
        self.assertIn("authority_certification", types)
        self.assertIn("compliance_disclaimer", types)

    def test_vllm_backend_parses_structured_json_and_writes_csv(self):
        fake_response = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "claims": [
                                    {
                                        "claim_text": "Sản phẩm giúp đặc trị dứt điểm viêm xoang.",
                                        "claim_source": "post_text",
                                        "claim_type": "medical_treatment",
                                        "source_quote": "đặc trị dứt điểm viêm xoang",
                                    },
                                    {
                                        "claim_text": "Sản phẩm đạt chuẩn GMP WHO.",
                                        "claim_source": "ocr_text",
                                        "claim_type": "authority_certification",
                                        "source_quote": "đạt chuẩn GMP WHO",
                                    },
                                ]
                            },
                            ensure_ascii=False,
                        )
                    }
                }
            ]
        }

        class _FakeHTTPResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_jsonl = root / "in.jsonl"
            out_jsonl = root / "out_claims.jsonl"
            out_csv = root / "out.csv"
            in_jsonl.write_text(
                json.dumps(
                    {
                        "pilot_sample_no": 1,
                        "post_id": "facebookads:999",
                        "platform": "facebookads",
                        "product_category": "thuoc",
                        "domain": None,
                        "media_uri": "s3://posts-media/FacebookAds_999.jpg",
                        "post_url": "https://www.facebook.com/ads/library/?id=999",
                        "post_text": "Xịt mũi đặc trị dứt điểm viêm xoang.",
                        "ocr_text": "Đạt chuẩn GMP WHO",
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

            with patch(
                "ai.stage3.claim_decomposer.urlopen",
                return_value=_FakeHTTPResp(json.dumps(fake_response).encode("utf-8")),
            ):
                stats = run_batch(
                    input_jsonl=in_jsonl,
                    out_jsonl=out_jsonl,
                    out_csv=out_csv,
                    dictionary_path=self.dict_path,
                    backend="vllm",
                )

            self.assertEqual(stats["total_claims"], 2)
            with out_csv.open("r", encoding="utf-8-sig", newline="") as fcsv:
                rows = list(csv.DictReader(fcsv))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["claim_id"], "C1")
            self.assertEqual(rows[1]["claim_source"], "ocr_text")
            self.assertEqual(rows[0]["review_status"], "unreviewed")

    def test_noise_cleanup_strips_emojis_addresses_and_garbled_ocr(self):
        post_text = (
            "🔬 Công nghệ BioAmicus chứa Lợi khuẩn giúp cải thiện tiêu hóa ❤ bền vững!\n"
            "📍 Số 1 Phố Đinh Liệt (cửa sau 97 Hàng Bạc), Phường Hoàn Kiếm, Hà Nội\n"
            "🏥 PK Nam Khoa số 1 Thành Phố Quy Nhơn\n"
            "Công ty Cổ phần Xuất Nhập khẩu Y tế Thành phố Hồ Chí Minh (YTECO)"
        )
        ocr_text = (
            "3.6 mo 225 40.0 theo khuyến nghị của WHO cho 2e.CorgsyTNHCuup 5chàHUầA Oi1g\n"
            "Bổ sung Vitamin C 1000mg và Kẽm giúp tăng đề kháng hiệu quả"
        )
        claims = decompose_claims(post_text, ocr_text, snapshot=self.snapshot, backend="rule", max_claims=10)
        texts = [c["claim_text"] for c in claims]
        self.assertEqual(len(texts), 2)
        self.assertFalse(any(ord(ch) > 0x2300 for t in texts for ch in t if ch not in "–—"))
        self.assertFalse(any("Đinh Liệt" in t or "Quy Nhơn" in t or "YTECO" in t for t in texts))
        self.assertFalse(any("CorgsyTNHCuup" in t or "Oi1g" in t for t in texts))
        self.assertTrue(any("BioAmicus" in t for t in texts))
        self.assertTrue(any("Vitamin C 1000mg" in t for t in texts))

    def test_require_claims_skips_empty_claim_posts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fb_path = root / "fb.jsonl"
            tiki_path = root / "tiki.jsonl"
            fb_rows = [
                {
                    "post_id": "facebookads:empty1",
                    "platform": "facebookads",
                    "product_category": "lam_dep",
                    "post_text": "Hôm nay shop mới về rất nhiều mẫu mã mới đẹp mắt dành cho khách hàng ghé xem nhé.",
                    "ocr_text": "",
                    "media_path": "data/media/FacebookAds_empty1.jpg",
                },
                {
                    "post_id": "facebookads:good1",
                    "platform": "facebookads",
                    "product_category": "lam_dep",
                    "post_text": "Tinh chất Collagen giúp làm đẹp da, mờ thâm nám hiệu quả sau thời gian sử dụng.",
                    "ocr_text": "",
                    "media_path": "data/media/FacebookAds_good1.jpg",
                },
            ]
            tiki_rows = [
                {
                    "post_id": "tiki:1.1",
                    "platform": "tiki",
                    "domain": "cosmetics",
                    "product_category": "lam_dep",
                    "post_text": "Kem dưỡng hỗ trợ phục hồi da nhạy cảm chính hãng từ Pháp.",
                    "ocr_text": "",
                    "media_path": "media/Tiki_1_1_01.jpg",
                }
            ]
            fb_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in fb_rows) + "\n", encoding="utf-8")
            tiki_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in tiki_rows) + "\n", encoding="utf-8")

            summary = sample_pilot_dataset(
                fb_path=fb_path,
                tiki_path=tiki_path,
                dictionary_path=self.dict_path,
                out_dir=root / "out",
                n_fb=1,
                n_tiki=1,
                seed=42,
                require_claims=True,
            )
            self.assertEqual(summary["total_selected"], 2)
            ids = json.loads((root / "out/pilot_100_ids.json").read_text(encoding="utf-8"))
            self.assertEqual(sorted(ids), ["facebookads:good1", "tiki:1.1"])


if __name__ == "__main__":
    unittest.main()
