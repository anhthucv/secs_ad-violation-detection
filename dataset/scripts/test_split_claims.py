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

    def test_split_strips_leading_whitespace_in_csv_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_csv = root / "spaced.csv"
            self._make_sample_csv(in_csv)
            text = in_csv.read_text(encoding="utf-8-sig")
            in_csv.write_text("    " + text, encoding="utf-8-sig")
            out_dir = root / "out"
            summary = split_claims_dataset(input_csv=in_csv, out_dir=out_dir, seed=42, trials=20)
            self.assertEqual(summary["total_posts"], 40)
            rows = [json.loads(line) for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertTrue(all(isinstance(r["sample_no"], int) and r["sample_no"] > 0 for r in rows))

    def test_split_supports_custom_label_col_and_inline_post_texts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_csv = root / "custom.csv"
            fields = [
                "no", "post_id", "platform", "product_category", "domain",
                "post_text", "ocr_text", "asr_text", "post_scope",
                "claim_id", "claim_source", "claim_type", "claim_text", "annotator",
            ]
            rows = []
            for idx in range(1, 21):
                is_tiki = idx > 14
                pid = f"tiki:{idx}.{idx}" if is_tiki else f"facebookads:{idx}"
                plat = "tiki" if is_tiki else "facebookads"
                rows.append({
                    "no": str(idx),
                    "post_id": pid,
                    "platform": plat,
                    "product_category": "tpcn",
                    "domain": "health",
                    "post_text": f"Bài viết {idx}",
                    "ocr_text": f"OCR {idx}",
                    "asr_text": "",
                    "post_scope": "IN_SCOPE",
                    "claim_id": "C1",
                    "claim_source": "post_text",
                    "claim_type": "medical_treatment",
                    "claim_text": f"Claim {idx}",
                    "annotator": "PROHIBITED_MEDICAL_CLAIM" if idx % 2 == 0 else "COMPLIANT",
                })
                # Add an INVALID_CLAIM row that must be excluded
                rows.append({
                    **rows[-1],
                    "claim_id": "C2",
                    "claim_text": f"Rác {idx}",
                    "annotator": "INVALID_CLAIM",
                })
            with in_csv.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)

            out_dir = root / "out"
            summary = split_claims_dataset(
                input_csv=in_csv,
                out_dir=out_dir,
                seed=42,
                trials=20,
                label_col="annotator",
                sample_no_col="no",
                emit_post_splits=True,
            )
            self.assertEqual(summary["total_posts"], 20)
            self.assertEqual(summary["total_claims"], 20)
            self.assertEqual(summary["post_overlap_count"], 0)

            tr = [json.loads(line) for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertTrue(all(r["label"] in ("COMPLIANT", "PROHIBITED_MEDICAL_CLAIM") for r in tr))
            self.assertTrue(all(isinstance(r["sample_no"], int) and r["sample_no"] > 0 for r in tr))

            total_post_rows = 0
            for s in ("train", "dev", "test"):
                p_rows = [json.loads(line) for line in (out_dir / f"post_{s}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
                total_post_rows += len(p_rows)
                self.assertTrue(all("Bài viết" in r["claim_text"] and "OCR" in r["claim_text"] for r in p_rows))
            self.assertEqual(total_post_rows, 20)


if __name__ == "__main__":
    unittest.main()
