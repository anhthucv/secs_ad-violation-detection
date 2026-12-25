"""Unit tests for build_gold_1000 sampling, claim extraction, pilot merge, and ZIP packaging."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.stage3.claim_decomposer import run_batch  # noqa: E402
from dataset.scripts.build_gold_1000 import (  # noqa: E402
    ANNOTATION_COLUMNS,
    CLAIMS_ONLY_COLUMNS,
    build_gold_1000,
)
from dataset.scripts.sample_pilot_100 import sample_pilot_dataset  # noqa: E402


class BuildGold1000Tests(unittest.TestCase):
    def setUp(self):
        self.dict_path = REPO_ROOT / "streaming/dictionaries/dictionary-v1.json"
        self.guideline_path = REPO_ROOT / "dataset/guideline.md"

    def test_build_gold_1000_disjoint_merge_schema_and_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fb_path = root / "fb.jsonl"
            tiki_path = root / "tiki.jsonl"
            pilot_dir = root / "pilot"
            out_dir = root / "gold_1000"
            zip_out = root / "gold_1000_drive_bundle.zip"

            fb_rows = []
            for idx in range(40):
                cat = ["xuong_khop", "lam_dep", "mien_dich", "thuoc"][idx % 4]
                txt = (
                    f"Viên uống {cat} mã {idx} hỗ trợ chữa khỏi đau nhức xương khớp và tăng đề kháng."
                    if idx % 2 == 0
                    else f"Sản phẩm chăm sóc sức khỏe {cat} mã {idx} bổ sung Vitamin C và kẽm mỗi ngày."
                )
                fb_rows.append(
                    {
                        "post_id": f"facebookads:{1000 + idx}",
                        "platform": "facebookads",
                        "product_category": cat,
                        "post_text": txt,
                        "ocr_text": "Đạt chuẩn GMP WHO" if idx % 3 == 0 else "",
                        "media_path": rf"data\media\FacebookAds_{1000 + idx}.jpg",
                        "post_url": f"https://www.facebook.com/ads/library/?id={1000 + idx}",
                    }
                )
            tiki_rows = []
            for idx in range(20):
                dom = ["healthcare", "cosmetics", "dietary_supplements", "pharmaceuticals"][idx % 4]
                tiki_rows.append(
                    {
                        "post_id": f"tiki:{2000 + idx}.{3000 + idx}",
                        "platform": "tiki",
                        "domain": dom,
                        "product_category": "khac",
                        "post_text": f"Sản phẩm Tiki {dom} mã {idx} bổ sung Collagen 1000mg hỗ trợ làm đẹp da hiệu quả.",
                        "ocr_text": "Thực phẩm này không phải là thuốc, không có tác dụng thay thế thuốc chữa bệnh",
                        "media_path": f"media/Tiki_{2000 + idx}_{3000 + idx}_01.jpg",
                        "post_url": f"https://tiki.vn/p-{2000 + idx}.html",
                    }
                )

            fb_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in fb_rows) + "\n", encoding="utf-8")
            tiki_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in tiki_rows) + "\n", encoding="utf-8")

            # Build a 20-post synthetic pilot (14 FB + 6 Tiki)
            sample_pilot_dataset(
                fb_path=fb_path,
                tiki_path=tiki_path,
                dictionary_path=self.dict_path,
                out_dir=pilot_dir,
                n_fb=14,
                n_tiki=6,
                seed=42,
            )
            run_batch(
                input_jsonl=pilot_dir / "pilot_100_posts.jsonl",
                out_jsonl=pilot_dir / "pilot_100_claims.jsonl",
                out_csv=pilot_dir / "pilot_100_annotation_labeled.csv",
                dictionary_path=self.dict_path,
                backend="rule",
                max_claims=4,
            )

            # Populate pilot labeled CSV + claims-only CSV
            with (pilot_dir / "pilot_100_annotation_labeled.csv").open("r", encoding="utf-8-sig", newline="") as fin:
                reader = list(csv.reader(fin))
            header, rows = reader[0], reader[1:]
            label_i = header.index("label")
            status_i = header.index("review_status")
            for row in rows:
                row[label_i] = "COMPLIANT"
                row[status_i] = "pending_review"
            with (pilot_dir / "pilot_100_annotation_labeled.csv").open("w", encoding="utf-8-sig", newline="") as fout:
                w = csv.writer(fout)
                w.writerow(header)
                w.writerows(rows)

            keep_idx = [i for i, col in enumerate(header) if col not in ("post_text_preview", "ocr_text_preview")]
            with (pilot_dir / "pilot_100_claims_labeled.csv").open("w", encoding="utf-8-sig", newline="") as fout:
                w = csv.writer(fout)
                w.writerow([header[i] for i in keep_idx])
                for row in rows:
                    w.writerow([row[i] for i in keep_idx])

            # Build merged gold set: 20 old + 20 new (14 FB + 6 Tiki) = 40 total
            summary = build_gold_1000(
                fb_path=fb_path,
                tiki_path=tiki_path,
                pilot_dir=pilot_dir,
                dictionary_path=self.dict_path,
                guideline_path=self.guideline_path,
                out_dir=out_dir,
                zip_out=zip_out,
                n_fb_new=14,
                n_tiki_new=6,
                seed=2026,
                max_claims=4,
            )

            self.assertEqual(summary["old_pilot_posts"], 20)
            self.assertEqual(summary["new_posts"], 20)
            self.assertEqual(summary["total_posts"], 40)
            self.assertEqual(summary["by_source_group"], {"facebook": 28, "tiki": 12})

            pilot_ids = set(json.loads((pilot_dir / "pilot_100_ids.json").read_text(encoding="utf-8")))
            new_ids = set(json.loads((out_dir / "new_900_ids.json").read_text(encoding="utf-8")))
            merged_ids = json.loads((out_dir / "gold_1000_ids.json").read_text(encoding="utf-8"))
            self.assertEqual(len(pilot_ids & new_ids), 0)
            self.assertEqual(len(merged_ids), 40)

            posts = [json.loads(l) for l in (out_dir / "gold_1000_posts.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([p["pilot_sample_no"] for p in posts], list(range(1, 41)))

            with (out_dir / "gold_1000_annotation.csv").open("r", encoding="utf-8-sig", newline="") as fin:
                ann = list(csv.reader(fin))
            self.assertEqual(ann[0], ANNOTATION_COLUMNS)
            old_count = len(rows)
            self.assertTrue(all(r[status_i] == "pending_review" and r[label_i] == "COMPLIANT" for r in ann[1 : 1 + old_count]))
            self.assertTrue(all(r[status_i] == "unreviewed" and r[label_i] == "" for r in ann[1 + old_count :]))

            with (out_dir / "gold_1000_claims_only.csv").open("r", encoding="utf-8-sig", newline="") as fin:
                co = list(csv.reader(fin))
            self.assertEqual(co[0], CLAIMS_ONLY_COLUMNS)
            self.assertEqual(len(co), len(ann))

            self.assertTrue(zip_out.is_file())
            with zipfile.ZipFile(zip_out, "r") as zf:
                self.assertIsNone(zf.testzip())
                names = set(zf.namelist())
                for expected in (
                    "gold_1000/gold_1000_annotation.csv",
                    "gold_1000/gold_1000_claims_only.csv",
                    "gold_1000/new_900_annotation.csv",
                    "gold_1000/new_900_claims_only.csv",
                    "gold_1000/gold_1000_posts.jsonl",
                    "gold_1000/gold_1000_claims.jsonl",
                    "gold_1000/gold_1000_ids.json",
                    "gold_1000/gold_1000_summary.json",
                    "gold_1000/guideline.md",
                    "gold_1000/README_ANNOTATION.md",
                ):
                    self.assertIn(expected, names)


if __name__ == "__main__":
    unittest.main()
