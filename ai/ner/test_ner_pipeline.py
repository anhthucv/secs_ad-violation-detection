"""Unit and contract tests for T06 PhoBERT-NER preparation, tokenizer conversion, and bundling."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.ner.build_silver_dataset import build_silver_dataset  # noqa: E402
from ai.ner.constants import ID2LABEL, LABEL2ID  # noqa: E402
from ai.ner.lexicons import clean_tiki_title, extract_silver_spans  # noqa: E402
from ai.ner.pack_bundle import pack_bundle  # noqa: E402
from ai.ner.phobert_tokenizer import build_phobert_tokenizer_dict, convert_phobert_tokenizer  # noqa: E402
from ai.ner.train_phobert_ner import (  # noqa: E402
    align_char_entities_to_tokens,
    map_encoded_offsets,
    resize_embeddings_if_needed,
)
from streaming.dictionary import file_payload, parse_snapshot  # noqa: E402
from streaming.ner import decode_entities, verified_bundle  # noqa: E402
from streaming.normalization import normalize  # noqa: E402


class NerPipelinePrepTests(unittest.TestCase):
    def test_silver_extraction_tiki_and_fb(self):
        self.assertEqual(
            clean_tiki_title("Máy Đo Huyết Áp Tự Động Kachi MK167 - Hàng Chính Hãng (Hộp 1 cái)"),
            "Máy Đo Huyết Áp Tự Động Kachi MK167",
        )

        snapshot = parse_snapshot(file_payload(REPO_ROOT / "streaming/dictionaries/dictionary-v1.json"))
        fb_raw = "💊𝐕𝐢ê𝐧 𝐔ố𝐧𝐠 𝐕𝐢𝐭𝐚𝐦𝐢𝐧 𝐂 𝟏𝟎𝟎𝟎𝐦𝐠 kết hợp Collagen và Kẽm giúp đẹp da"
        norm_fb = normalize(fb_raw, snapshot.replacements)
        spans = extract_silver_spans(norm_fb)
        labels_by_text = {(s["label"], s["text"]) for s in spans}
        self.assertIn(("ACTIVE_INGREDIENT", "Vitamin C"), labels_by_text)
        self.assertIn(("ACTIVE_INGREDIENT", "Collagen"), labels_by_text)
        self.assertIn(("ACTIVE_INGREDIENT", "Kẽm"), labels_by_text)
        for s in spans:
            self.assertEqual(norm_fb[s["start"] : s["end"]], s["text"])

        # Ensure non-overlapping invariant
        for prev, nxt in zip(spans, spans[1:]):
            self.assertLessEqual(prev["end"], nxt["start"])

        tiki_text = "Máy Đo Huyết Áp Cơ Microlife AG1-20 là thiết bị đo huyết áp chính xác."
        tiki_spans = extract_silver_spans(
            tiki_text,
            tiki_title="Máy Đo Huyết Áp Cơ Microlife AG1-20 - Hàng chính hãng",
            brand_name="Microlife",
        )
        self.assertEqual(
            tiki_spans,
            [{"start": 0, "end": 35, "label": "PRODUCT", "text": "Máy Đo Huyết Áp Cơ Microlife AG1-20"}],
        )

    def test_silver_dataset_builder_grouped_split_and_chunk_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tiki_path = root / "tiki.jsonl"
            fb_path = root / "fb.jsonl"
            out_dir = root / "silver"

            tiki_rows = []
            for idx in range(25):
                title = f"Viên uống Omega-3 Krill Oil Mẫu {idx}"
                text = (
                    f"{title}. Thành phần chính chứa Omega-3, DHA, EPA và Vitamin E. "
                    + " ".join(["Hỗ trợ chăm sóc sức khỏe hằng ngày."] * 25)
                )
                tiki_rows.append(
                    {
                        "post_id": f"tiki:{1000 + idx}",
                        "platform": "tiki",
                        "post_text": text,
                        "ocr_text": "Omega-3 1000mg",
                        "metadata": {"title": title, "brand_name": "Krill"},
                    }
                )
            fb_rows = [
                {
                    "post_id": f"facebook:{2000 + idx}",
                    "platform": "facebook",
                    "post_text": f"Viên uống Collagen Eundan {idx} bổ sung Vitamin C và Biotin mỗi ngày.",
                    "ocr_text": "",
                }
                for idx in range(15)
            ] + [
                {
                    "post_id": f"facebook:{3000 + idx}",
                    "platform": "facebook",
                    "post_text": "Chào cả nhà buổi sáng vui vẻ nhé!",
                    "ocr_text": "",
                }
                for idx in range(10)
            ]
            tiki_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in tiki_rows) + "\n", encoding="utf-8")
            fb_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in fb_rows) + "\n", encoding="utf-8")

            stats = build_silver_dataset(
                input_paths=[tiki_path, fb_path],
                dictionary_path=REPO_ROOT / "streaming/dictionaries/dictionary-v1.json",
                out_dir=out_dir,
                max_words=60,
                max_chars=350,
                neg_ratio=0.2,
                seed=7,
            )
            self.assertEqual(stats["input_posts"], 50)

            split_post_ids: dict[str, set[str]] = {}
            for split in ("train", "dev", "test"):
                lines = (out_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
                split_post_ids[split] = set()
                for line in lines:
                    rec = json.loads(line)
                    split_post_ids[split].add(rec["post_id"])
                    self.assertLessEqual(len(rec["text"].split()), 60)
                    self.assertLessEqual(len(rec["text"]), 350)
                    for ent in rec["entities"]:
                        self.assertEqual(rec["text"][ent["start"] : ent["end"]], ent["text"])

            self.assertTrue(split_post_ids["train"].isdisjoint(split_post_ids["dev"]))
            self.assertTrue(split_post_ids["train"].isdisjoint(split_post_ids["test"]))
            self.assertTrue(split_post_ids["dev"].isdisjoint(split_post_ids["test"]))
            self.assertTrue((out_dir / "stats.json").is_file())

    def test_phobert_tokenizer_json_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vocab = root / "vocab.txt"
            merges = root / "bpe.codes"
            vocab.write_text(
                "\n".join([
                    "Viên_uống 100",
                    "Gluco@@ 90",
                    "sa@@ 80",
                    "Glucosa@@ 85",
                    "mine 70",
                    "@@ 10",
                ]) + "\n",
                encoding="utf-8",
            )
            merges.write_text(
                "#version: 0.2\nGluco sa 10\nt_triển </w> 5\n",
                encoding="utf-8",
            )

            tok_dict = build_phobert_tokenizer_dict(vocab, merges)
            self.assertEqual(tok_dict["pre_tokenizer"], {"type": "WhitespaceSplit"})
            model_vocab = tok_dict["model"]["vocab"]
            self.assertEqual(model_vocab["<s>"], 0)
            self.assertEqual(model_vocab["<pad>"], 1)
            self.assertEqual(model_vocab["</s>"], 2)
            self.assertEqual(model_vocab["<unk>"], 3)
            self.assertEqual(model_vocab["Viên_uống</w>"], 4)
            self.assertEqual(model_vocab["Gluco"], 5)
            self.assertEqual(model_vocab["sa"], 6)
            self.assertEqual(model_vocab["Glucosa"], 7)
            self.assertEqual(model_vocab["mine</w>"], 8)
            self.assertEqual(model_vocab["@@</w>"], 9)
            self.assertEqual(model_vocab["<mask>"], 10)
            self.assertEqual(tok_dict["model"]["end_of_word_suffix"], "</w>")
            self.assertEqual(tok_dict["model"]["merges"], ["Gluco sa"])

            # Prefer official tokenizer.json in a local model directory when present
            official = root / "tokenizer.json"
            official.write_text('{"version":"official-1.0"}', encoding="utf-8")
            copied = root / "out_tokenizer.json"
            convert_phobert_tokenizer(root, copied)
            self.assertEqual(copied.read_text(encoding="utf-8"), '{"version":"official-1.0"}')

    def test_pack_bundle_passes_verified_bundle_and_prunes_unused_segmenter_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_onnx = root / "src_model.onnx"
            tok_json = root / "src_tokenizer.json"
            seg_src = root / "vncorenlp_cache"
            out_bundle = root / "bundle"

            model_onnx.write_bytes(b"mock-onnx-bytes")
            tok_json.write_text('{"version":"1.0"}', encoding="utf-8")
            (seg_src / "models" / "wordsegmenter").mkdir(parents=True)
            (seg_src / "models" / "ner").mkdir(parents=True)
            (seg_src / "VnCoreNLP-1.2.jar").write_bytes(b"jar-bytes")
            (seg_src / "models" / "wordsegmenter" / "vi-vocab").write_bytes(b"vocab-bytes")
            # Extra unused file should be pruned automatically unless keep_all_segmenter=True
            (seg_src / "models" / "ner" / "unused.model").write_bytes(b"heavy-unused")

            summary = pack_bundle(
                model_onnx=model_onnx,
                tokenizer_json=tok_json,
                out_dir=out_bundle,
                segmenter_dir=seg_src,
                segmentation="vncorenlp",
                version="phobert-ner-test-v1",
            )
            self.assertEqual(summary["version"], "phobert-ner-test-v1")
            self.assertFalse((out_bundle / "segmenter" / "models" / "ner").exists())

            verified = verified_bundle(out_bundle)
            self.assertEqual(verified.segmentation, "vncorenlp")
            self.assertEqual(
                verified.labels,
                ("O", "B-PRODUCT", "I-PRODUCT", "B-ACTIVE_INGREDIENT", "I-ACTIVE_INGREDIENT"),
            )

            # Identity mode bundle also passes verified_bundle() without segmenter/
            id_bundle = root / "bundle_identity"
            pack_bundle(
                model_onnx=model_onnx,
                tokenizer_json=tok_json,
                out_dir=id_bundle,
                segmentation="identity",
            )
            self.assertEqual(verified_bundle(id_bundle).segmentation, "identity")

    def test_pack_bundle_rejects_symlink_in_segmenter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_onnx = root / "model.onnx"
            tok_json = root / "tokenizer.json"
            seg_src = root / "seg_with_link"
            (seg_src / "models" / "wordsegmenter").mkdir(parents=True)
            model_onnx.write_bytes(b"onnx")
            tok_json.write_text("{}", encoding="utf-8")
            (seg_src / "VnCoreNLP-1.2.jar").write_bytes(b"jar")
            target = root / "external.txt"
            target.write_text("secret", encoding="utf-8")
            link_path = seg_src / "models" / "wordsegmenter" / "vi-vocab"
            try:
                os.symlink(target, link_path)
            except OSError:
                self.skipTest("OS does not permit unprivileged symlinks in this test environment")

            with self.assertRaisesRegex(ValueError, "symlinks"):
                pack_bundle(
                    model_onnx=model_onnx,
                    tokenizer_json=tok_json,
                    out_dir=root / "bundle",
                    segmenter_dir=seg_src,
                    segmentation="vncorenlp",
                )

    def test_bio_alignment_roundtrip_with_streaming_decode_entities(self):
        text = "Viên uống\nVitamin C 1000mg tốt."
        segmented = "Viên_uống Vitamin C 1000mg tốt ."
        # Simulate offsets produced by Tokenizer on `segmented` (including <s>=0 and </s>=len)
        raw_offsets = [
            (0, 0),    # <s>
            (0, 9),    # Viên_uống
            (10, 17),  # Vitamin
            (18, 19),  # C
            (20, 26),  # 1000mg
            (27, 30),  # tốt
            (31, 32),  # .
            (32, 32),  # </s>
        ]
        token_spans = map_encoded_offsets(text, segmented, raw_offsets, use_segmented_positions=True)
        entities = [
            {"start": 10, "end": 19, "label": "ACTIVE_INGREDIENT", "text": "Vitamin C"},
        ]
        label_ids = align_char_entities_to_tokens(token_spans, entities)
        self.assertEqual(
            [ID2LABEL[idx] if idx != -100 else "IGN" for idx in label_ids],
            ["IGN", "O", "B-ACTIVE_INGREDIENT", "I-ACTIVE_INGREDIENT", "O", "O", "O", "IGN"],
        )

        # Round-trip through streaming.ner.decode_entities
        pred_labels = [ID2LABEL[idx] if idx != -100 else "O" for idx in label_ids]
        decoded = decode_entities(text, token_spans, pred_labels, [0.99] * len(pred_labels))
        self.assertEqual(len(decoded), 1)
        self.assertEqual(decoded[0]["type"], "ACTIVE_INGREDIENT")
        self.assertEqual(decoded[0]["text"], "Vitamin C")
        self.assertEqual(decoded[0]["start"], 10)
        self.assertEqual(decoded[0]["end"], 19)

    def test_resize_embeddings_without_config_unk_token_id(self):
        import numpy as np  # noqa: PLC0415
        from types import SimpleNamespace  # noqa: PLC0415

        class _FakeEmbedding:
            def __init__(self, rows: int, dim: int):
                self.weight = np.arange(rows * dim, dtype=np.float32).reshape(rows, dim)

        class _FakeModel:
            def __init__(self):
                # Deliberately omit `unk_token_id` to match RobertaConfig in transformers
                self.config = SimpleNamespace(vocab_size=6)
                self._emb = _FakeEmbedding(6, 4)

            def resize_token_embeddings(self, new_size: int):
                grown = np.zeros((new_size, 4), dtype=np.float32)
                grown[: self.config.vocab_size] = self._emb.weight
                self._emb.weight = grown
                self.config.vocab_size = new_size

            def get_input_embeddings(self):
                return self._emb

        class _FakeTok:
            def get_vocab_size(self) -> int:
                return 9

            def token_to_id(self, token: str):
                return 3 if token == "<unk>" else None

        model = _FakeModel()
        new_size = resize_embeddings_if_needed(model, _FakeTok(), torch_mod=None)
        self.assertEqual(new_size, 9)
        self.assertEqual(model.config.vocab_size, 9)
        unk_row = model.get_input_embeddings().weight[3]
        for row_idx in range(6, 9):
            self.assertTrue(np.array_equal(model.get_input_embeddings().weight[row_idx], unk_row))


if __name__ == "__main__":
    unittest.main()
