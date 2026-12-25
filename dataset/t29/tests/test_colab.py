"""Colab package and vector merge, with fake posts and vectors. No GPU, model or network."""

import contextlib
import io
import json
import re
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

from dataset.t29 import colab, colab_embed, job
from streaming.job import local_session

REVISION = "a" * 40
RUNTIME = {"device": "fake", "dtype": "float32", "torch": "0", "transformers": "0"}
SECRET = "0912 345 678"


class FakeEncoder:
    """Deterministic unit vectors; tokens are words plus two special tokens."""

    calls = 0

    def __init__(self, *_):
        self.model = types.SimpleNamespace(dtype="fake")

    def tokenizer(self, texts, truncation):
        return {"input_ids": [[0] * (len(text.split()) + 2) for text in texts]}

    def encode(self, texts, batch_size=16):
        type(self).calls += len(texts)
        out = np.zeros((len(texts), 1024), dtype=np.float32)
        for index, text in enumerate(texts):
            out[index, int(colab_embed.text_hash(text)[:8], 16) % 1024] = 1
        return out


def make_rows(count):
    rows = []
    for index in range(count):
        text = f"bài mẫu số {index} " + ("dài " * 1100 if index == 0 else "")
        rows.append({"source": "facebook", "post_id": f"facebookads:{index}", "text": text,
                     "text_sha256": colab_embed.text_hash(text), "dataset_version": "fixture-v1"})
    return rows


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


class PartTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="t29-parts-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rows = colab_embed.load_input(write_rows(self.root / "in.jsonl", make_rows(450)))
        self.options = {"revision": REVISION, "input_sha256": "x", "runtime": RUNTIME}

    def test_resume_on_a_new_machine(self):
        def stop(finished):
            if finished == 400:
                raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            colab_embed.embed(FakeEncoder(), self.rows, self.root / "a", on_part=stop, **self.options)
        archive = Path(colab_embed.zip_parts(self.root / "a", self.root / "progress.zip"))
        with self.assertRaisesRegex(ValueError, "not finished"):
            colab_embed.combine(self.rows, self.root / "a", self.root / "early.npz", input_sha256="x")

        self.assertEqual(colab_embed.add_parts(archive.read_bytes(), self.root / "b"), 2)
        before = FakeEncoder.calls
        colab_embed.embed(FakeEncoder(), self.rows, self.root / "b", **self.options)
        self.assertEqual(FakeEncoder.calls - before, 50)
        self.assertEqual(colab_embed.combine(self.rows, self.root / "b", self.root / "all.npz", input_sha256="x"), 1)
        keys, counts, vectors, meta = colab_embed.load(self.root / "all.npz")
        self.assertEqual(keys, [colab_embed.key(row) for row in self.rows])
        np.testing.assert_array_equal(vectors, FakeEncoder().encode([row["text"] for row in self.rows]))
        self.assertEqual((meta["model_revision"], meta["runtimes"]), (REVISION, [RUNTIME]))

    def test_foreign_parts_are_refused(self):
        colab_embed.embed(FakeEncoder(), self.rows, self.root / "a", **self.options)
        with self.assertRaisesRegex(ValueError, "another input"):
            colab_embed.saved_parts(self.root / "a", self.rows, "other")
        with self.assertRaisesRegex(ValueError, "different model"):
            colab_embed.embed(FakeEncoder(), self.rows, self.root / "a", **{**self.options, "revision": "b" * 40})


class NotebookTests(unittest.TestCase):
    def setUp(self):
        self.notebook = json.loads(colab.NOTEBOOK.read_text(encoding="utf-8"))
        self.code = ["".join(cell["source"]) for cell in self.notebook["cells"] if cell["cell_type"] == "code"]

    def test_has_no_output_data_or_secret(self):
        for cell in self.notebook["cells"]:
            if cell["cell_type"] == "code":
                self.assertEqual((cell["outputs"], cell["execution_count"]), ([], None))
        text = colab.NOTEBOOK.read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"facebookads:\d|tiki:\d|hf_[A-Za-z0-9]{20}|/Users/|\b[0-9a-f]{40}\b", text))

    def test_cells_run_and_resume_with_fakes(self):
        """Run every cell, lose the machine after the first part, then resume from the download."""
        with tempfile.TemporaryDirectory(prefix="t29-notebook-") as tmp:
            root = Path(tmp).resolve()
            source = write_rows(root / "t29_input.jsonl", make_rows(250))
            package = root / "package.zip"
            paths = {"t29_input.jsonl": source, **colab.CODE}
            with zipfile.ZipFile(package, "w") as archive:
                for name, path in paths.items():
                    archive.write(path, name)
                archive.writestr("manifest.json", json.dumps(
                    {"sha256": {name: colab_embed.file_hash(path) for name, path in paths.items()}}))
            uploads, downloads, requested = [{"a.zip": package.read_bytes()}], [], []
            cuda = types.SimpleNamespace(is_available=lambda: True, get_device_name=lambda _: "fake",
                                         reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 0)
            files = types.SimpleNamespace(upload=lambda: uploads.pop(0), download=lambda path: downloads.append(Path(path)))

            class Api:
                def model_info(self, model, revision):
                    requested.append(revision)
                    names = ["config.json", "pytorch_model.bin", "colbert_linear.pt", "onnx/model.onnx"]
                    return types.SimpleNamespace(sha=revision or REVISION,
                                                 siblings=[types.SimpleNamespace(rfilename=name) for name in names])

            def snapshot(model, revision, allow_patterns):
                self.assertEqual(sorted(allow_patterns), ["config.json", "pytorch_model.bin"])
                return str(root)

            fakes = {"torch": types.SimpleNamespace(cuda=cuda, __version__="0"),
                     "transformers": types.SimpleNamespace(__version__="0"),
                     "google.colab": types.SimpleNamespace(files=files),
                     "huggingface_hub": types.SimpleNamespace(HfApi=Api, snapshot_download=snapshot)}
            log = io.StringIO()

            def session(folder, last):
                folder.mkdir()
                scope = {}
                with contextlib.chdir(folder), mock.patch.dict(sys.modules, fakes), \
                        mock.patch.object(sys, "path", list(sys.path)), \
                        mock.patch("ai.rag.index_laws.Encoder", FakeEncoder), contextlib.redirect_stdout(log):
                    sys.modules.pop("colab_embed", None)
                    for cell in self.code[:last]:
                        exec(compile(re.sub(r"(?m)^%.*$", "", cell), "cell", "exec"), scope)
                return scope

            first = session(root / "one", 5)
            colab_embed.embed(FakeEncoder(), first["rows"][:200], root / "one/t29_work/parts", revision=REVISION,
                              input_sha256=first["INPUT_SHA256"], runtime=RUNTIME)
            progress = Path(colab_embed.zip_parts(root / "one/t29_work/parts", root / "progress.zip"))
            uploads.append({"a.zip": package.read_bytes(), "b.zip": progress.read_bytes()})
            session(root / "two", len(self.code))
            self.assertEqual(requested, [None, REVISION])
            self.assertEqual([path.name for path in downloads], ["t29_vectors.npz", "t29_progress_00250.zip"])
            self.assertEqual(len(colab_embed.load(downloads[0])[0]), 250)
            self.assertIn("đã có vector từ trước: 200", log.getvalue())
            self.assertNotIn("bài mẫu", log.getvalue())


class MergeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = local_session()
        cls.addClassCleanup(cls.spark.stop)
        cls.spark.sparkContext.setLogLevel("ERROR")
        tmp = tempfile.TemporaryDirectory(prefix="t29-merge-")
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        texts = [f"Viên uống collagen hỗ trợ làm đẹp da, gọi {SECRET}", "Kem trị nám hiệu quả cho phụ nữ sau sinh",
                 "Kem tr.ị n.á.m hiệu quả cho phụ nữ sau sinh", "Áo khoác vải dù màu xanh đi dạo cuối tuần"]
        source = write_rows(cls.root / "posts.jsonl", [
            {"post_id": f"{platform}:{index}", "platform": platform, "post_text": text, "media_path": None,
             "post_url": "https://example.invalid/p"}
            for platform in ("facebookads", "tiki") for index, text in enumerate(texts)])
        cls.run_path = str(cls.root / "run")
        with contextlib.redirect_stdout(io.StringIO()):
            job.run(cls.spark, inputs=[str(source)], bases=[str(cls.root)], references=[None], output=cls.run_path,
                    dataset_version="fixture-v1", preprocess_only=True)
        colab.export(cls.spark, cls.run_path, cls.root / "package")
        with zipfile.ZipFile(cls.root / "package" / colab.PACKAGE_NAME) as archive:
            cls.names = archive.namelist()
            cls.content = archive.read(colab.INPUT_NAME).decode("utf-8")
        cls.rows = [json.loads(line) for line in cls.content.splitlines()]
        cls.good = cls.root / "good.npz"
        cls.save(cls.good, cls.rows)

    @classmethod
    def save(cls, path, rows, **meta):
        colab_embed.save(path, rows, [5] * len(rows), FakeEncoder().encode([row["text"] for row in rows]), {
            "model": colab_embed.MODEL, "model_revision": REVISION, "max_length": 1024, "runtimes": [RUNTIME],
            "dataset_version": "fixture-v1", "input_sha256": "x", **meta})

    def test_export_contains_only_the_agreed_fields(self):
        self.assertEqual(len(self.rows), 6)
        self.assertTrue(all(tuple(row) == colab_embed.FIELDS for row in self.rows))
        self.assertNotIn(SECRET, self.content)
        self.assertNotIn("example.invalid", self.content)
        self.assertEqual(set(self.names), {colab.INPUT_NAME, "manifest.json", *colab.CODE})
        self.assertEqual({path.name for path in (self.root / "package").iterdir()},
                         {colab.PACKAGE_NAME, "colab_bge_m3.ipynb", "COLAB.md"})
        with self.assertRaisesRegex(ValueError, "new or empty"):
            colab.export(self.spark, self.run_path, self.root / "package")

    def test_merge_and_no_overwrite(self):
        output = self.root / "merged"
        with contextlib.redirect_stdout(io.StringIO()) as log:
            colab.merge(self.spark, self.run_path, self.good, output)
        self.assertIn('"status": "verified"', log.getvalue())
        expected = {colab_embed.key(row)[:2]: FakeEncoder().encode([row["text"]])[0].tolist() for row in self.rows}
        posts = self.spark.read.parquet(str(output / "posts")).collect()
        self.assertEqual({(row.source, row.post_id): row.embedding for row in posts}, expected)
        self.assertEqual({row.model_version for row in posts}, {f"BAAI/bge-m3@{REVISION}"})
        with self.assertRaisesRegex(ValueError, "already exists"):
            colab.merge(self.spark, self.run_path, self.good, output)

    def test_bad_vectors_are_refused_before_writing(self):
        changed = [{**self.rows[0], "text_sha256": "0" * 64}, *self.rows[1:]]
        extra = [*self.rows, {**self.rows[0], "post_id": "facebookads:99"}]
        cases = {"1 missing, 0 extra": (self.rows[1:], {}), "0 missing, 1 extra": (extra, {}),
                 "1 repeated": ([*self.rows, self.rows[0]], {}), "text hash differs": (changed, {}),
                 "model version": (self.rows, {"model_revision": None}),
                 "40-character": (self.rows, {"model_revision": "latest"}),
                 "another dataset version": (self.rows, {"dataset_version": "v0"})}
        for index, (message, (rows, meta)) in enumerate(cases.items()):
            with self.subTest(message):
                self.save(self.root / f"bad{index}.npz", rows, **meta)
                with self.assertRaisesRegex(ValueError, message):
                    colab.merge(self.spark, self.run_path, self.root / f"bad{index}.npz", self.root / "never")
        with np.load(self.good) as data:
            good = dict(data)
        for name, vectors, message in (("short", good["vectors"][:, :1023], "1024 dimensions"),
                                       ("zero", good["vectors"] * 0, "L2-normalized"),
                                       ("nan", good["vectors"] * np.float32("nan"), "finite")):
            with self.subTest(name):
                np.savez(self.root / f"{name}.npz", **{**good, "vectors": vectors})
                with self.assertRaisesRegex(ValueError, message):
                    colab.merge(self.spark, self.run_path, self.root / f"{name}.npz", self.root / "never")
        (self.root / "cut.npz").write_bytes(self.good.read_bytes()[:500])
        with self.assertRaisesRegex(ValueError, "not a readable"):
            colab.merge(self.spark, self.run_path, self.root / "cut.npz", self.root / "never")
        self.assertFalse((self.root / "never").exists())


if __name__ == "__main__":
    unittest.main()
