import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from streaming.ner import decode_entities, segmented_positions, verified_bundle


class NerContractTests(unittest.TestCase):
    def test_segments_align_with_unicode_and_inserted_punctuation_spaces(self):
        text = "Viên uống\nABC, chất_X."
        segmented = "Viên_uống ABC , chất_X ."
        offsets = segmented_positions(text, segmented)
        mapped = [i for i in offsets[:9] if i is not None]
        self.assertEqual(text[mapped[0]:mapped[-1] + 1], "Viên uống")
        self.assertEqual("".join(text[i] for i in offsets if i is not None), "ViênuốngABC,chất_X.")
        with self.assertRaisesRegex(ValueError, "changed"):
            segmented_positions("thuốc", "thuoc")
        with self.assertRaisesRegex(ValueError, "changed"):
            segmented_positions("AB", "A_B")

    def test_bio_spans_scores_and_stray_i(self):
        text = "ABC Forte có kẽm"
        entities = decode_entities(text, [None, (0, 3), (4, 9), (10, 12), (13, 16), None],
                                   ["O", "B-PRODUCT", "I-PRODUCT", "O", "I-ACTIVE_INGREDIENT", "O"],
                                   [1, .9, .7, 1, .8, 1])
        self.assertEqual([(e["type"], e["start"], e["end"], e["text"]) for e in entities],
                         [("PRODUCT", 0, 9, "ABC Forte"), ("ACTIVE_INGREDIENT", 13, 16, "kẽm")])
        self.assertAlmostEqual(entities[0]["score"], .8)
        self.assertEqual(decode_entities("", [], [], []), [])

    def test_bundle_rejects_unrelated_labels_and_missing_artifacts(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        doc = {"version": "contract-fixture", "source": "fixture", "license": "fixture",
               "logits": "logits", "segmentation": "identity", "max_tokens": 128, "pad_id": 1,
               "labels": ["O", "B-LOC"], "sha256": {}}
        manifest = root / "manifest.json"
        manifest.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "labels"):
            verified_bundle(root)
        doc["labels"] = ["O", "B-PRODUCT", "B-ACTIVE_INGREDIENT"]
        manifest.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            verified_bundle(root)
        doc["sha256"] = {"model.onnx": hashlib.sha256(b"").hexdigest(), "tokenizer.json": ""}
        manifest.write_text(json.dumps(doc))
        with self.assertRaises(FileNotFoundError):
            verified_bundle(root)

    def test_worker_rejects_bundle_changed_after_driver_validation(self):
        from streaming.spark_ner import engine_for

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        files = {"model.onnx": b"checksum fixture, not a model", "tokenizer.json": b"{}"}
        for name, body in files.items():
            (root / name).write_bytes(body)
        doc = {"version": "fixture", "source": "fixture", "license": "fixture",
               "logits": "logits", "segmentation": "identity", "max_tokens": 128, "pad_id": 1,
               "labels": ["O", "B-PRODUCT", "B-ACTIVE_INGREDIENT"],
               "sha256": {name: hashlib.sha256(body).hexdigest() for name, body in files.items()}}
        (root / "manifest.json").write_text(json.dumps(doc))
        manifest = verified_bundle(root)
        (root / "tokenizer.json").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            engine_for(manifest)

    def test_bundle_rejects_segmenter_symlink_and_unlisted_file(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        segmenter = root / "segmenter"
        segmenter.mkdir()
        (segmenter / "unlisted").write_text("test fixture")
        doc = {"version": "fixture", "source": "fixture", "license": "fixture",
               "logits": "logits", "segmentation": "vncorenlp", "max_tokens": 128, "pad_id": 1,
               "labels": ["O", "B-PRODUCT", "B-ACTIVE_INGREDIENT"],
               "sha256": {"model.onnx": "", "tokenizer.json": ""}}
        (root / "manifest.json").write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "all VNCoreNLP assets"):
            verified_bundle(root)
        (segmenter / "linked-models").symlink_to(root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "must not use symlinks"):
            verified_bundle(root)

    def test_worker_batch_errors_are_distinct_from_skipped_and_no_match(self):
        from streaming.spark_ner import batch_results

        unavailable = Mock(side_effect=RuntimeError("load error"))
        batches = [([True, False], ["ABC", ""]), ([True], ["Vitamin K"])]
        self.assertEqual(list(batch_results(batches, None, unavailable)), [
            [("error", "model_load_failed", None), ("skipped", "invalid_or_empty", None)],
            [("error", "model_load_failed", None)],
        ])
        unavailable.assert_called_once()

        # Test the worker adapter contract, not model inference.
        engine = Mock()
        engine.infer.side_effect = [RuntimeError("tensor failure"), [("no_match", None, [])]]
        load = Mock(return_value=engine)
        results, = batch_results([([True] * 9, ["fixture"] * 9)], None, load)
        self.assertEqual([len(call.args[0]) for call in engine.infer.call_args_list], [8, 1])
        self.assertEqual(results[:8], [("error", "inference_failed", None)] * 8)
        self.assertEqual(results[8], ("no_match", None, []))
