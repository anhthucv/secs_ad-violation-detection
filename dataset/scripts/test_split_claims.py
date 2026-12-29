"""Unit tests for leak-free 70/15/15 claim splitting grouped by `post_id`."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset.scripts.split_claims_70_15_15 import split_claims_dataset  # noqa: E402


class SplitClaimsTests(unittest.TestCase):
    def _make_sample_csv(self, path: Path) -> None:
        fields = [
            "sample_no", "post_id", "platform", "product_category", "domain",
            "media_uri", "post_url", "claim_id", "claim_source", "claim_type",
            "claim_text", "matched_phrase_ids", "label", "regulation_reference",
            "annotation_reason", "annotator", "review_status",
        ]
        labels = [
            "COMPLIANT",
            "PROHIBITED_MEDICAL_CLAIM",
            "EXAGGERATED_ABSOLUTE_CLAIM",
            "NEI",
            "MISLEADING_AUTHORITY_ENDORSEMENT",
            "METADATA_MISMATCH_OR_UNVERIFIED_REG",
        ]
        rows = []
        for idx in range(1, 41):
            is_tiki = idx > 28
            pid = f"tiki:{100 + idx}.{200 + idx}" if is_tiki else f"facebookads:{100 + idx}"
            plat = "tiki" if is_tiki else "facebookads"
            for cid in range(1, 4):
                lbl = labels[(idx + cid) % len(labels)] if (idx + cid) % 5 == 0 else (
                    "PROHIBITED_MEDICAL_CLAIM" if (idx + cid) % 3 == 0 else "COMPLIANT"
                )
                rows.append({
                    "sample_no": str(idx),
                    "post_id": pid,
                    "platform": plat,
                    "product_category": "lam_dep",
                    "domain": "cosmetics" if is_tiki else "",
                    "media_uri": f"s3://posts-media/m_{idx}.jpg",
                    "post_url": "https://example.com",
                    "claim_id": f"C{cid}",
                    "claim_source": "post_text",
                    "claim_type": "general_health_claim",
                    "claim_text": f"Mẫu claim {idx}-{cid}",
                    "matched_phrase_ids": "",
                    "label": lbl,
                    "regulation_reference": "Ref",
                    "annotation_reason": "Reason",
                    "annotator": "",
                    "review_status": "pending_review",
                })
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def test_split_preserves_totals_zero_leakage_and_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_csv = root / "in.csv"
            self._make_sample_csv(in_csv)

            out1 = root / "s1"
            out2 = root / "s2"
            sum1 = split_claims_dataset(input_csv=in_csv, out_dir=out1, seed=42)
            sum2 = split_claims_dataset(input_csv=in_csv, out_dir=out2, seed=42)

            self.assertEqual(sum1["total_posts"], 40)
            self.assertEqual(sum1["total_claims"], 120)
            self.assertEqual(sum1["post_overlap_count"], 0)
            self.assertEqual(sum1["splits"]["train"]["posts"], 28)
            self.assertEqual(sum1["splits"]["dev"]["posts"], 6)
            self.assertEqual(sum1["splits"]["test"]["posts"], 6)

            ids1 = json.loads((out1 / "split_ids.json").read_text(encoding="utf-8"))
            ids2 = json.loads((out2 / "split_ids.json").read_text(encoding="utf-8"))
            self.assertEqual(ids1, ids2)

            # Verify binary mapping & claim completeness in dev.jsonl
            dev_records = [
                json.loads(line)
                for line in (out1 / "dev.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(dev_records), 18)
            for rec in dev_records:
                if rec["label"] == "COMPLIANT":
                    self.assertEqual(rec["binary_label"], "COMPLIANT")
                    self.assertEqual(rec["binary_label_id"], 0)
                else:
                    self.assertEqual(rec["binary_label"], "FLAGGED_OR_NEI")
                    self.assertEqual(rec["binary_label_id"], 1)

    def test_holdout_posts_stay_out_of_train_and_post_rows_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_csv = root / "in.csv"
            self._make_sample_csv(in_csv)
            with in_csv.open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            for r in rows:
                if r["sample_no"] in ("3", "30"):
                    r["annotator"] = "Nghia,Phuoc,Thu"
            with in_csv.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            posts = root / "posts.jsonl"
            posts.write_text(
                "".join(json.dumps({"post_id": p, "post_text": "bài " + p, "ocr_text": "", "asr_text": "nói"}) + "\n"
                        for p in {r["post_id"] for r in rows}),
                encoding="utf-8",
            )
            args = dict(input_csv=in_csv, out_dir=root / "s", trials=50, holdout_shared=True, posts_jsonl=posts)
            summary = split_claims_dataset(**args, holdout_ids={"facebookads:101", "facebookads:102", "not-in-data"})
            self.assertEqual((summary["holdout_posts"], summary["holdout_posts_in_train"]), (4, 0))
            self.assertEqual(summary["splits"]["train"]["posts"], 28)

            test_posts = [json.loads(x) for x in (root / "s/post_test.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(test_posts), 6)
            for p in test_posts:
                labels = {r["label"] for r in rows if r["post_id"] == p["post_id"]} - {"COMPLIANT", "NEI"}
                self.assertEqual(p["label"] != "COMPLIANT", bool(labels))
                self.assertIn("nói", p["claim_text"])

            with self.assertRaises(ValueError):
                split_claims_dataset(**args, holdout_ids={f"facebookads:{100 + i}" for i in range(1, 28)})


if __name__ == "__main__":
    unittest.main()
