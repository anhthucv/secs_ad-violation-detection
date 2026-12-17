"""Unit and pipeline-compatibility tests for Tiki media flattening & JSONL sync."""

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

import prepare_tiki_media as prep  # noqa: E402
from adapter.post_event import to_post_event  # noqa: E402
from streaming.schema import ParsedRecord, parse_record  # noqa: E402


def _make_sample_tree(root: Path) -> Path:
    src = root / "tiki_artifacts" / "tiki"
    d1 = src / "2768165.50419043"
    d1.mkdir(parents=True)
    (d1 / "image_01.jpg").write_bytes(b"jpg-data-1")
    (d1 / "image_02.png").write_bytes(b"png-data-2")
    (d1 / "metadata.json").write_text("{}", encoding="utf-8")
    (d1 / "raw_payload.json").write_text("{}", encoding="utf-8")

    d2 = src / "113657153.113657154"
    d2.mkdir(parents=True)
    (d2 / "image_01.PNG").write_bytes(b"png-data-main")
    (d2 / "image_02.avif").write_bytes(b"avif-unsupported")
    (d2 / "metadata.json").write_text("{}", encoding="utf-8")

    d3 = src / "544425.74349353"
    d3.mkdir(parents=True)
    (d3 / "metadata.json").write_text("{}", encoding="utf-8")

    d4 = src / "999999.111"
    d4.mkdir(parents=True)
    (d4 / "image_01.jpg").write_bytes(b"")  # 0-byte must be ignored
    return src


class PrepareTikiMediaTests(unittest.TestCase):
    def test_build_flat_filename_conventions(self):
        self.assertEqual(
            prep.build_flat_filename("2768165.50419043", "image_01.jpg"),
            "Tiki_2768165_50419043_01.jpg",
        )
        self.assertEqual(
            prep.build_flat_filename("113657153.113657154", "image_01.PNG"),
            "Tiki_113657153_113657154_01.png",
        )
        self.assertEqual(
            prep.build_flat_filename("12345", "Tiki_12345_01.jpg"),
            "Tiki_12345_01.jpg",
        )

    def test_prepare_tiki_media_primary_only_and_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _make_sample_tree(root)
            out_media = root / "flat_media"

            mapping, stats = prep.prepare_tiki_media(src, out_media, mode="auto", all_images=False)
            self.assertEqual(stats["scanned_dirs"], 4)
            self.assertEqual(stats["dirs_with_images"], 2)
            self.assertEqual(stats["dirs_without_images"], 2)
            self.assertEqual(stats["selected_images"], 2)
            self.assertEqual(stats["extra_images_skipped"], 1)
            self.assertEqual(stats["zero_byte_skipped"], ["999999.111/image_01.jpg"])
            self.assertEqual(stats["unsupported_files_skipped"], ["113657153.113657154/image_02.avif"])

            self.assertEqual(
                mapping,
                {
                    "113657153.113657154": ["Tiki_113657153_113657154_01.png"],
                    "2768165.50419043": ["Tiki_2768165_50419043_01.jpg"],
                },
            )
            flat_entries = sorted(p.name for p in out_media.iterdir())
            self.assertEqual(
                flat_entries,
                ["Tiki_113657153_113657154_01.png", "Tiki_2768165_50419043_01.jpg"],
            )
            self.assertFalse(any(p.is_dir() for p in out_media.iterdir()))

            # Second run must be idempotent
            _, stats2 = prep.prepare_tiki_media(src, out_media, mode="auto", all_images=False)
            self.assertEqual(stats2["created"], 0)
            self.assertEqual(stats2["skipped_existing"], 2)

    def test_prepare_tiki_media_all_images_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _make_sample_tree(root)
            out_media = root / "flat_all"

            mapping, stats = prep.prepare_tiki_media(src, out_media, mode="copy", all_images=True)
            self.assertEqual(stats["selected_images"], 3)
            self.assertEqual(
                mapping["2768165.50419043"],
                ["Tiki_2768165_50419043_01.jpg", "Tiki_2768165_50419043_02.png"],
            )

    def test_update_jsonl_and_downstream_post_event_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _make_sample_tree(root)
            out_media = root / "cleaned" / "media"
            jsonl_path = root / "cleaned" / "tiki_cleaned_merged.jsonl"

            rows = [
                {
                    "post_id": "tiki:2768165.50419043",
                    "source_post_id": "2768165.50419043",
                    "platform": "tiki",
                    "post_text": "Máy đo huyết áp Microlife chính hãng.",
                    "media_path": "tiki_posts_artifacts/tiki/2768165.50419043/image_01.jpg",
                    "crawled_at": "2026-11-29T15:10:17+00:00",
                    "metadata": {
                        "stable_id": "2768165.50419043",
                        "local_media_paths": ["tiki_posts_artifacts/tiki/2768165.50419043/image_01.jpg"],
                    },
                },
                {
                    "post_id": "tiki:544425.74349353",
                    "source_post_id": "544425.74349353",
                    "platform": "tiki",
                    "post_text": "Sản phẩm không có ảnh.",
                    "media_path": None,
                    "crawled_at": "2026-11-29T15:10:18+00:00",
                    "metadata": {"stable_id": "544425.74349353", "local_media_paths": []},
                },
                {
                    "post_id": "tiki:888888.1",
                    "source_post_id": "888888.1",
                    "platform": "tiki",
                    "post_text": "Thiếu ảnh nguồn.",
                    "media_path": "tiki_posts_artifacts/tiki/888888.1/image_01.jpg",
                    "crawled_at": "2026-11-29T15:10:19+00:00",
                    "metadata": {"stable_id": "888888.1"},
                },
            ]
            jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            jsonl_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

            mapping, _ = prep.prepare_tiki_media(src, out_media, mode="copy")
            j_stats = prep.update_jsonl_media_paths(jsonl_path, mapping, path_prefix="media")
            self.assertEqual(j_stats["total_rows"], 3)
            self.assertEqual(j_stats["updated_rows"], 1)
            self.assertEqual(j_stats["null_media_rows"], 1)
            self.assertEqual(j_stats["missing_in_src"], ["tiki:888888.1"])

            updated = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(updated[0]["media_path"], "media/Tiki_2768165_50419043_01.jpg")
            self.assertEqual(
                updated[0]["metadata"]["local_media_paths"],
                ["media/Tiki_2768165_50419043_01.jpg"],
            )
            self.assertIsNone(updated[1]["media_path"])
            self.assertEqual(updated[2]["media_path"], "tiki_posts_artifacts/tiki/888888.1/image_01.jpg")

            # Verify 5_upload_media.py flat-file discovery + adapter.post_event + streaming.schema
            upload_candidates = [p for p in out_media.iterdir() if p.is_file()]
            self.assertEqual(len(upload_candidates), 2)

            event = to_post_event(
                updated[0],
                event_id="evt-1",
                replay_run_id="run-1",
                ingested_at="2026-12-17T10:00:00Z",
                media_uri_prefix="s3://posts-media/",
            )
            self.assertEqual(event["content_type"], "text_image")
            self.assertEqual(
                event["media_items"],
                [{"type": "image", "path": "s3://posts-media/Tiki_2768165_50419043_01.jpg"}],
            )
            parsed = parse_record(json.dumps(event))
            self.assertIsInstance(parsed, ParsedRecord)


if __name__ == "__main__":
    unittest.main()
