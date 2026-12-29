"""Unit tests for Stage 3 MinIO media I/O, OCR/ASR enrichment, vLLM client, and local orchestration."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.stage3.claim_decomposer import check_vllm_health  # noqa: E402
from ai.stage3.enrichment import _cached_whisper_model, run_asr_for_post, run_ocr_for_post  # noqa: E402
from ai.stage3.media_io import extract_media_items, fetch_media_file, parse_s3_uri  # noqa: E402
from ai.stage3.run_stage3 import errors_path, main, run_pipeline  # noqa: E402
from ai.stage3.tasks import decompose_claims_sync, enrich_media_sync, process_post_sync  # noqa: E402


class _FakeHTTPResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class Stage3WorkerTests(unittest.TestCase):
    def setUp(self):
        self.dict_path = REPO_ROOT / "streaming/dictionaries/dictionary-v1.json"

    def test_parse_s3_uri_and_extract_media_items_dedup(self):
        bucket, key = parse_s3_uri("s3://posts-media/FacebookAds_123.mp4")
        self.assertEqual((bucket, key), ("posts-media", "FacebookAds_123.mp4"))
        with self.assertRaises(ValueError):
            parse_s3_uri("http://example.com/a.mp4")

        items = extract_media_items({
            "media_items": [{"type": "video", "path": "s3://posts-media/v.mp4"}],
            "media_uri": "s3://posts-media/v.mp4",
            "media_path": "data\\media\\v.mp4",
        })
        self.assertEqual(items, [{"type": "video", "path": "s3://posts-media/v.mp4"}])
        self.assertEqual(
            extract_media_items({"media_uri": "s3://posts-media/a.mp4", "media_path": "data\\media\\a.mp4"}),
            [{"type": "video", "path": "s3://posts-media/a.mp4"}],
        )
        self.assertEqual(
            extract_media_items({"media_path": "data\\media\\img.jpg"}),
            [{"type": "image", "path": "data\\media\\img.jpg"}],
        )

    def test_fetch_media_file_s3_downloads_and_cleans_tempfile(self):
        downloaded_paths: list[Path] = []

        class _FakeS3:
            def download_file(self, bucket, key, filename):
                self.last = (bucket, key, filename)
                Path(filename).write_bytes(b"fake-video-bytes")

        fake_s3 = _FakeS3()
        with patch("ai.stage3.media_io._s3_client", return_value=fake_s3):
            with fetch_media_file(
                "s3://posts-media/demo.mp4",
                endpoint="http://127.0.0.1:9000",
                access_key="minioadmin",
                secret_key="secret",
            ) as local_path:
                downloaded_paths.append(local_path)
                self.assertTrue(local_path.is_file())
                self.assertEqual(local_path.read_bytes(), b"fake-video-bytes")
                self.assertEqual(local_path.suffix, ".mp4")

        self.assertFalse(downloaded_paths[0].exists())

    def test_asr_and_ocr_enrichment_reuse_live_and_error_isolation(self):
        # Reuse path
        reused = run_asr_for_post({"post_id": "p1", "transcript_text": "uống là khỏi bệnh"})
        self.assertEqual(reused["asr_status"], "reused")
        self.assertEqual(reused["asr_text"], "uống là khỏi bệnh")

        # Live ASR path using stub ai.asr.transcribe module + fake local video
        with tempfile.TemporaryDirectory() as tmp:
            vid = Path(tmp) / "clip.mp4"
            vid.write_bytes(b"00")
            fake_mod = types.SimpleNamespace(
                load=lambda m, device="cuda", compute_type="float16": ("MODEL", m, device),
                transcribe=lambda model, p: ("Cam kết khỏi hẳn sau 7 ngày", 12.345),
            )
            _cached_whisper_model.cache_clear()
            with patch.dict(sys.modules, {"ai.asr.transcribe": fake_mod}):
                res = run_asr_for_post(
                    {"post_id": "p2", "media_uri": str(vid)},
                    model_dir="fake-ct2-dir",
                    device="cpu",
                    compute_type="int8",
                )
            self.assertEqual(res["asr_status"], "ok")
            self.assertEqual(res["asr_text"], "Cam kết khỏi hẳn sau 7 ngày")
            self.assertEqual(res["audio_seconds"], 12.35)

            # Corrupt video error must be caught cleanly per post
            def _boom(model, p):
                raise RuntimeError("corrupt audio stream")

            fake_err_mod = types.SimpleNamespace(load=fake_mod.load, transcribe=_boom)
            _cached_whisper_model.cache_clear()
            with patch.dict(sys.modules, {"ai.asr.transcribe": fake_err_mod}):
                err_res = run_asr_for_post({"post_id": "p3", "media_uri": str(vid)}, model_dir="fake-ct2-dir")
            self.assertEqual(err_res["asr_status"], "error")
            self.assertIn("corrupt audio stream", err_res["asr_error"])

        ocr_reused = run_ocr_for_post({"post_id": "p4", "ocr_text": "Đạt chuẩn GMP"})
        self.assertEqual(ocr_reused, {"ocr_text": "Đạt chuẩn GMP", "ocr_status": "reused"})
        ocr_skip = run_ocr_for_post({"post_id": "p5"})
        self.assertEqual(ocr_skip, {"ocr_text": "", "ocr_status": "skipped_no_image"})

    def test_vllm_fenced_json_health_and_fallback_rule(self):
        health_payload = {"data": [{"id": "Qwen/Qwen2.5-7B-Instruct-AWQ"}]}
        with patch("ai.stage3.claim_decomposer.urlopen", return_value=_FakeHTTPResp(json.dumps(health_payload).encode("utf-8"))):
            health = check_vllm_health("http://127.0.0.1:8000/v1")
        self.assertTrue(health["ok"])
        self.assertEqual(health["models"], ["Qwen/Qwen2.5-7B-Instruct-AWQ"])

        fenced_claims = {
            "claims": [
                {
                    "claim_text": "Sản phẩm đặc trị dứt điểm viêm khớp.",
                    "claim_source": "asr_text",
                    "claim_type": "medical_treatment",
                    "source_quote": "đặc trị dứt điểm viêm khớp",
                },
                {
                    "claim_text": "Thực phẩm này không phải là thuốc.",
                    "claim_source": "ocr_text",
                    "claim_type": "compliance_disclaimer",
                    "source_quote": "Thực phẩm này không phải là thuốc",
                },
            ]
        }
        vllm_resp = {
            "choices": [
                {
                    "message": {
                        "content": "```json\n" + json.dumps(fenced_claims, ensure_ascii=False) + "\n```"
                    }
                }
            ]
        }
        post = {
            "post_id": "facebookads:777",
            "platform": "facebookads",
            "product_category": "xuong_khop",
            "post_text": "Viên uống xương khớp chính hãng giúp giảm đau nhức.",
            "ocr_text": "Thực phẩm này không phải là thuốc.",
            "transcript_text": "Sản phẩm đặc trị dứt điểm viêm khớp hoàn toàn.",
        }
        with patch("ai.stage3.claim_decomposer.urlopen", return_value=_FakeHTTPResp(json.dumps(vllm_resp).encode("utf-8"))):
            out = process_post_sync(post, dictionary_path=self.dict_path, backend="vllm")

        self.assertEqual(out["backend"], "vllm")
        self.assertEqual(out["claim_status"], "ok")
        self.assertEqual(out["asr_status"], "reused")
        self.assertEqual(out["ocr_status"], "reused")
        self.assertEqual(out["claim_count"], 2)
        self.assertEqual({c["claim_source"] for c in out["claims"]}, {"asr_text", "ocr_text"})

        # Explicit error when fallback_rule=False, clean fallback when fallback_rule=True
        with patch("ai.stage3.claim_decomposer.urlopen", side_effect=OSError("connection refused")):
            with self.assertRaises(OSError):
                decompose_claims_sync(post, dictionary_path=self.dict_path, backend="vllm", fallback_rule=False)
            fb_out = decompose_claims_sync(post, dictionary_path=self.dict_path, backend="vllm", fallback_rule=True)
        self.assertEqual(fb_out["claim_status"], "fallback_rule")
        self.assertEqual(fb_out["backend"], "rule")
        self.assertIn("connection refused", fb_out["vllm_error"])
        self.assertGreaterEqual(fb_out["claim_count"], 1)

    def test_vllm_step_retries_dropped_connections_only(self):
        post = {"post_id": "p1", "post_text": "Bổ sung kẽm.", "ocr_text": "x", "transcript_text": "y"}
        ok = {"post_id": "p1", "claims": [], "claim_count": 0}
        cases = [
            ([TimeoutError(), ConnectionResetError(), ok], None, 3),
            ([TimeoutError()] * 3, TimeoutError, 3),
            ([URLError("connection refused")], URLError, 1),
        ]
        for effects, expected_error, calls in cases:
            with self.subTest(effects=effects), patch("ai.stage3.tasks.time.sleep") as sleep, patch(
                "ai.stage3.tasks.enrich_media_sync", wraps=enrich_media_sync
            ) as enrich, patch("ai.stage3.tasks.decompose_claims_sync", side_effect=effects) as decompose:
                if expected_error:
                    with self.assertRaises(expected_error):
                        process_post_sync(post)
                else:
                    self.assertEqual(process_post_sync(post)["post_id"], "p1")
                self.assertEqual(decompose.call_count, calls)
                self.assertEqual([c.args for c in sleep.call_args_list], [(3,)] * (calls - 1))
                self.assertEqual(enrich.call_count, 1)

    def test_celery_mode_is_rejected(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as caught:
            main(["--input", "posts.jsonl", "--mode", "celery"])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("--mode", stderr.getvalue())
        self.assertIn("celery", stderr.getvalue())

    def test_run_stage3_cli_local_mode_writes_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_jsonl = root / "posts.jsonl"
            out_jsonl = root / "stage3.jsonl"
            in_jsonl.write_text(
                json.dumps(
                    {
                        "post_id": "tiki:1.2",
                        "platform": "tiki",
                        "domain": "dietary_supplements",
                        "post_text": "Bổ sung Vitamin C 1000mg và Kẽm giúp tăng sức đề kháng hiệu quả.",
                        "ocr_text": "Thực phẩm này không phải là thuốc, không có tác dụng thay thế thuốc chữa bệnh.",
                        "media_uri": "s3://posts-media/Tiki_1_2_01.jpg",
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            summary = run_pipeline(
                input_jsonl=in_jsonl,
                out_jsonl=out_jsonl,
                mode="local",
                options={"dictionary_path": str(self.dict_path), "backend": "rule"},
            )
            self.assertEqual(summary["posts_processed"], 1)
            self.assertEqual(summary["posts_with_claims"], 1)
            lines = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(lines), 1)
            self.assertEqual(lines[0]["post_id"], "tiki:1.2")
            self.assertGreaterEqual(lines[0]["claim_count"], 2)


class Stage3BatchTests(unittest.TestCase):
    """Batch durability, with `process_post_sync` faked."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.input = Path(tmp.name) / "posts.jsonl"
        self.out = Path(tmp.name) / "out.jsonl"
        self.write_input([f"p{i}" for i in range(1, 5)])

    def write_input(self, ids):
        self.input.write_text("".join(json.dumps({"post_id": i, "post_text": "bí mật"}) + "\n" for i in ids), encoding="utf-8")

    @staticmethod
    def result(post_id, **extra):
        return {"post_id": post_id, "backend": "vllm", "claim_status": "ok", "claim_count": 1,
                "ocr_status": "ok", "asr_status": "ok", **extra}

    def run_cli(self, *args, effects=None):
        """Run the CLI; `effects` maps post_id to an exception or extra result fields."""
        effects = effects or {}
        self.calls = []

        def fake(post, **_):
            pid = post["post_id"]
            self.calls.append(pid)
            effect = effects.get(pid, {})
            if isinstance(effect, BaseException):
                raise effect
            return self.result(pid, **effect)

        stdout, stderr = io.StringIO(), io.StringIO()
        with patch("ai.stage3.run_stage3.process_post_sync", side_effect=fake), contextlib.redirect_stdout(
            stdout
        ), contextlib.redirect_stderr(stderr):
            code = main(["--input", str(self.input), "--out-jsonl", str(self.out), *args])
        self.stderr = stderr.getvalue()
        return code, json.loads(stdout.getvalue())

    def rows(self, path=None):
        return [json.loads(line) for line in (path or self.out).read_text(encoding="utf-8").splitlines()]

    def ids(self):
        return [r["post_id"] for r in self.rows()]

    def test_killed_run_keeps_results_and_resumes(self):
        with self.assertRaises(KeyboardInterrupt):
            self.run_cli(effects={"p3": KeyboardInterrupt()})
        self.assertEqual(self.ids(), ["p1", "p2"])

        code, summary = self.run_cli("--resume")
        self.assertEqual((code, self.calls), (0, ["p3", "p4"]))
        self.assertEqual(self.ids(), ["p1", "p2", "p3", "p4"])
        self.assertEqual((summary["posts_total"], summary["posts_processed"], summary["posts_skipped"]), (4, 2, 2))

    def test_claim_error_is_logged_and_retried_on_resume(self):
        code, summary = self.run_cli(effects={"p2": OSError("bí mật")})
        self.assertEqual((code, self.ids()), (1, ["p1", "p3", "p4"]))
        self.assertEqual((summary["posts_processed"], summary["posts_failed"], summary["claim_errors"]), (3, 1, 1))
        [error] = self.rows(errors_path(self.out))
        self.assertEqual(set(error), {"post_id", "stage", "error_type", "failed_at"})
        self.assertEqual((error["post_id"], error["stage"], error["error_type"]), ("p2", "claims", "OSError"))

        code, _ = self.run_cli("--resume")
        self.assertEqual((code, self.calls), (0, ["p2"]))
        self.assertEqual(len(self.rows(errors_path(self.out))), 1)  # history is kept

    def test_ocr_and_asr_errors_are_logged_but_count_as_success(self):
        code, summary = self.run_cli(effects={
            "p1": {"ocr_status": "error", "ocr_error": "RuntimeError: bí mật"},
            "p2": {"asr_status": "error", "asr_error": "FileNotFoundError: bí mật"},
        })
        self.assertEqual((code, self.ids()), (0, ["p1", "p2", "p3", "p4"]))
        self.assertEqual((summary["ocr_errors"], summary["asr_errors"], summary["claim_errors"]), (1, 1, 0))
        errors = self.rows(errors_path(self.out))
        self.assertEqual([(e["post_id"], e["stage"], e["error_type"]) for e in errors],
                         [("p1", "ocr", "RuntimeError"), ("p2", "asr", "FileNotFoundError")])
        self.assertTrue(all(set(e) == {"post_id", "stage", "error_type", "failed_at"} for e in errors))
        self.run_cli("--resume")
        self.assertEqual(self.calls, [])

    def test_unfinished_last_line(self):
        first = json.dumps(self.result("p1")) + "\n"
        second = json.dumps(self.result("p2", note="chữ"), ensure_ascii=False).encode()
        cut = second[: second.index("ữ".encode()) + 1]  # stops inside a UTF-8 character
        for tail, calls in ((cut, ["p2", "p3", "p4"]), (second, ["p3", "p4"])):
            with self.subTest(complete=tail is second):
                self.out.write_bytes(first.encode() + tail)
                code, _ = self.run_cli("--resume")
                self.assertEqual((code, self.calls), (0, calls))
                self.assertEqual(self.ids(), ["p1", "p2", "p3", "p4"])

    def test_refuses_unsafe_files_without_touching_them(self):
        good = json.dumps(self.result("p1")) + "\n"
        for content, args, message in ((good, [], "--resume"), ("{broken\n" + good, ["--resume"], "line 1")):
            with self.subTest(message=message):
                self.out.write_text(content, encoding="utf-8")
                stderr = io.StringIO()
                with patch("ai.stage3.run_stage3.process_post_sync") as process, contextlib.redirect_stderr(
                    stderr
                ), self.assertRaises(SystemExit) as caught:
                    main(["--input", str(self.input), "--out-jsonl", str(self.out), *args])
                self.assertEqual(caught.exception.code, 2)
                self.assertIn(message, stderr.getvalue())
                process.assert_not_called()
                self.assertEqual(self.out.read_text(encoding="utf-8"), content)

    def test_missing_or_repeated_post_id_is_refused(self):
        for ids in (["p1", "p1"], ["p1", None]):
            with self.subTest(ids=ids):
                self.write_input(ids)
                with self.assertRaises(ValueError):
                    run_pipeline(input_jsonl=self.input, out_jsonl=self.out)
                self.assertFalse(self.out.exists())

    def test_stops_early_only_on_consecutive_errors(self):
        self.write_input([f"p{i}" for i in range(1, 9)])
        down = OSError("down")
        code, summary = self.run_cli(effects={f"p{i}": down for i in range(2, 9)})  # default limit is 5
        self.assertEqual((code, self.calls), (1, [f"p{i}" for i in range(1, 7)]))
        self.assertTrue(summary["stopped_early"])
        self.assertEqual((summary["posts_failed"], summary["posts_not_run"]), (5, 2))
        self.assertIn("--resume", self.stderr)

        effects = {"p2": down, "p4": down, "p6": down}  # a success in between resets the count
        code, summary = self.run_cli("--resume", "--max-consecutive-errors", "2", effects=effects)
        self.assertEqual((code, summary["stopped_early"], summary["posts_failed"]), (1, False, 3))


if __name__ == "__main__":
    unittest.main()
