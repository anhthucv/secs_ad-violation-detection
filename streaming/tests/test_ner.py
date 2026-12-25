import hashlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from streaming.ner import ModelBundle, OnnxEngine, decode_entities, segmented_positions, verified_bundle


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

    def test_segments_allow_vietnamese_tone_placement_normalization(self):
        text = "Viên uống Collagen Thủy Phân giúp sức khỏe tiêu hóa."
        segmented = "Viên uống Collagen_Thuỷ Phân giúp sức_khoẻ tiêu_hoá ."
        offsets = segmented_positions(text, segmented)
        self.assertEqual(len(offsets), len(segmented))
        for tok in ("Collagen_Thuỷ", "sức_khoẻ", "tiêu_hoá"):
            start = segmented.index(tok)
            span = [i for i in offsets[start : start + len(tok)] if i is not None]
            expected = tok.replace("_", " ").replace("Thuỷ", "Thủy").replace("khoẻ", "khỏe").replace("hoá", "hóa")
            self.assertEqual(text[span[0] : span[-1] + 1], expected)

    def test_segments_allow_astral_emoji_low16_truncation_from_vncorenlp(self):
        text = "🏆 Khương Thảo Đan 👉 #100k"
        segmented = "\uf3c6 Khương_Thảo_Đan \uf449 # 100 k"
        offsets = segmented_positions(text, segmented)
        self.assertEqual(len(offsets), len(segmented))
        start = segmented.index("Khương_Thảo_Đan")
        span = [i for i in offsets[start : start + len("Khương_Thảo_Đan")] if i is not None]
        self.assertEqual(text[span[0] : span[-1] + 1], "Khương Thảo Đan")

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

    def test_cli_reports_explicitly_configured_bundle_missing(self):
        from streaming.pipeline import main

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        args = ["streaming.pipeline", "--dictionary", "streaming/dictionaries/demo.json",
                "--model-bundle", str(root / "missing"), "--output", str(root / "output"),
                "--checkpoint", str(root / "checkpoint")]
        errors = io.StringIO()
        with patch.object(sys, "argv", args), redirect_stderr(errors), self.assertRaises(SystemExit) as stop:
            main()
        self.assertEqual(stop.exception.code, 2)
        self.assertIn("invalid --model-bundle", errors.getvalue())
        self.assertFalse((root / "checkpoint").exists())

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

    def test_failed_chunk_retries_only_its_rows_with_same_engine(self):
        from streaming.spark_ner import batch_results

        def infer(texts):
            if "bad" in texts:
                raise RuntimeError("tensor failure")
            return [("no_match", None, [])] * len(texts)

        engine = Mock()
        engine.infer.side_effect = infer
        load = Mock(return_value=engine)
        results = list(batch_results([([True] * 9, ["bad", *(["good"] * 8)]),
                                      ([True], ["other"])], None, load))
        self.assertEqual(results[0], [("error", "inference_failed", None)] + [("no_match", None, [])] * 8)
        self.assertEqual(results[1], [("no_match", None, [])])
        self.assertEqual([len(call.args[0]) for call in engine.infer.call_args_list], [8] + [1] * 10)
        load.assert_called_once()


@unittest.skipUnless(importlib.util.find_spec("numpy"), "NER array tests require numpy")
class OnnxAdapterTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("tokenizers"), "requires the tokenizers package")
    def test_tokenizer_offsets_map_segmented_words_back_to_normalized_text(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import WhitespaceSplit

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "Dầu_cá": 1, "kẽm": 2}, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = WhitespaceSplit()
        tokenizer.save(str(root / "tokenizer.json"))
        engine = OnnxEngine.__new__(OnnxEngine)
        engine.bundle = SimpleNamespace(max_tokens=8)
        engine.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        engine.segmenter = Mock()
        engine.segmenter.word_segment.return_value = ["Dầu_cá kẽm"]

        encoded, spans = engine.encode("Dầu cá\nkẽm")
        self.assertEqual(encoded.ids, [1, 2])
        self.assertEqual(spans, [(0, 6), (7, 10)])

    def test_token_offsets_padding_labels_scores_and_row_errors(self):
        import numpy as np

        engine = OnnxEngine.__new__(OnnxEngine)
        engine.bundle = ModelBundle(Path("."), "stub-v1", "stub", ("O", "B-PRODUCT", "B-ACTIVE_INGREDIENT"),
                                    "identity", 8, 1, "logits")
        engine.np = np
        engine.inputs = {"input_ids": "tensor(int64)", "attention_mask": "tensor(int32)"}
        engine.segmenter = None
        engine.tokenizer = Mock()
        engine.session = Mock()
        engine.tokenizer.encode.side_effect = [
            SimpleNamespace(ids=[0, 2, 3], attention_mask=[1, 1, 1], offsets=[(0, 0), (0, 3), (4, 7)]),
            RuntimeError("tokenizer error"),
            SimpleNamespace(ids=[4], attention_mask=[1], offsets=[(0, 50)]),
            SimpleNamespace(ids=[5], attention_mask=[1], offsets=[(0, 3)]),
            SimpleNamespace(ids=[6], attention_mask=[1], offsets=[(0, 3)]),
        ]
        engine.session.run.return_value = [np.array([
            [[5, 0, 0], [0, 5, 0], [0, 0, 5]],
            [[float("nan"), 0, 0], [0, 0, 0], [0, 0, 0]],
            [[5, 0, 0], [float("nan"), 0, 0], [0, 0, 0]],
        ])]

        success, tokenize_error, span_error, tensor_error, no_match, invalid = engine.infer(
            ["ABC kẽm", "bad", "bad", "bad", "xyz", None],
        )
        self.assertEqual(success[:2], ("success", None))
        self.assertEqual([(e["type"], e["text"], e["start"], e["end"]) for e in success[2]],
                         [("PRODUCT", "ABC", 0, 3), ("ACTIVE_INGREDIENT", "kẽm", 4, 7)])
        self.assertAlmostEqual(success[2][0]["score"], 1 / (1 + 2 * np.exp(-5)))
        self.assertEqual(tokenize_error, ("error", "tokenization_or_length", None))
        self.assertEqual(span_error, tokenize_error)
        self.assertEqual(tensor_error, ("error", "inference_failed", None))
        self.assertEqual(no_match, ("no_match", None, []))
        self.assertEqual(invalid, ("skipped", "invalid_or_empty", None))
        outputs, inputs = engine.session.run.call_args.args
        self.assertEqual(outputs, ["logits"])
        self.assertEqual(inputs["input_ids"].tolist(), [[0, 2, 3], [5, 1, 1], [6, 1, 1]])
        self.assertEqual(inputs["attention_mask"].tolist(), [[1, 1, 1], [1, 0, 0], [1, 0, 0]])
        self.assertEqual(inputs["attention_mask"].dtype, np.int32)


class WorkerStub:
    def infer(self, texts):
        results = []
        for text in texts:
            if text == "lỗi":
                raise RuntimeError("stub inference error")
            if text == "không ABC kẽm":
                entities = decode_entities(text, [(6, 9), (10, 13)], ["B-PRODUCT", "B-ACTIVE_INGREDIENT"], [.9, .8])
                results.append(("success", None, entities))
            else:
                results.append(("no_match", None, []))
        return results


def load_stub(bundle):
    return WorkerStub()


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("pyspark", "pandas", "pyarrow")),
                     "configured Spark NER test requires PySpark, Pandas and Arrow")
class SparkNerTests(unittest.TestCase):
    def test_configured_stub_on_stream_preserves_upstream_fields(self):
        import base64

        from streaming.dictionary import file_payload, parse_snapshot
        from streaming.enrichment import enrich_phrases
        from streaming.job import local_session, parse_messages, write_parquet
        from streaming.spark_ner import batch_results, enrich_ner
        from streaming.tests.test_parser import to_event

        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="se363-ner-stub-")))
        source = root / "source"
        source.mkdir()
        texts = ["ko ABC kẽm", "lỗi", "giảm cân cấp tốc", ""]
        values = [json.dumps({**to_event({"post_id": "fixture:1", "post_text": "x"}), "post_text": text},
                             ensure_ascii=False).encode() for text in texts] + [b'{"post_id":']
        records = [{"topic": "stub", "partition": 0, "offset": i, "key": "aw==",
                    "value": base64.b64encode(value).decode()} for i, value in enumerate(values)]
        (source / "batch.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))
        spark = local_session(kafka=os.environ.get("SE363_SPARK_KAFKA_INTEGRATION") == "1")
        self.addCleanup(spark.stop)
        messages = spark.readStream.schema(
            "topic string, partition int, offset long, timestamp timestamp, timestampType int, key binary, value binary",
        ).json(str(source))
        snapshot = parse_snapshot(file_payload(Path("streaming/dictionaries/demo.json")))
        phrases = enrich_phrases(parse_messages(messages), snapshot)
        bundle = ModelBundle(root, "stub-v1", "stub", ("O", "B-PRODUCT", "B-ACTIVE_INGREDIENT"),
                             "identity", 8, 1, "logits")
        with patch("streaming.spark_ner.batch_results", partial(batch_results, load_engine=load_stub)):
            enriched = enrich_ner(phrases, bundle)
            query = write_parquet(enriched, root / "parquet", root / "checkpoint", available_now=True)
            try:
                self.assertTrue(query.awaitTermination(60))
            finally:
                if query.isActive:
                    query.stop()
        rows = spark.read.parquet(str(root / "parquet")).orderBy("offset").collect()
        self.assertEqual([bytes(row.raw_value) for row in rows], values)
        self.assertEqual([(row.topic, row.partition, row.offset, bytes(row.key)) for row in rows],
                         [("stub", 0, i, b"k") for i in range(5)])
        self.assertEqual([row.event.post_text for row in rows[:3]], texts[:3])
        self.assertEqual((rows[3].error_reason, rows[3].event), ("invalid_field_value", None))
        self.assertEqual(rows[0].normalized_text, "không ABC kẽm")
        self.assertEqual(rows[2].phrase_matches[0].phrase_id, "demo-fast-weight-loss")
        self.assertEqual([row.dictionary_version for row in rows], [snapshot.version] * 5)
        self.assertEqual([row.ner_model_version for row in rows], ["stub-v1"] * 5)
        self.assertEqual([(row.ner_status, row.ner_reason) for row in rows], [
            ("success", None), ("error", "inference_failed"), ("no_match", None),
            ("skipped", "invalid_or_empty"), ("skipped", "invalid_or_empty"),
        ])
        self.assertEqual([(e.type, e.text, e.start, e.end, e.score) for e in rows[0].entities],
                         [("PRODUCT", "ABC", 6, 9, .9), ("ACTIVE_INGREDIENT", "kẽm", 10, 13, .8)])
        self.assertEqual([row.entities for row in rows[1:]], [None, [], None, None])
        print("SPARK03_STUB_STREAM_PASS rows=5 success=1 no_match=1 error=1 skipped=2", flush=True)
