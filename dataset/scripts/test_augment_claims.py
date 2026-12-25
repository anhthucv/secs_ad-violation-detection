"""Unit tests for appending missing ASR/claims without touching labelled rows."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset.scripts import augment_claims as ac  # noqa: E402

HEADER = ["sample_no", "post_id", "post_scope", "", "claim_id", "claim_source", "claim_type",
          "claim_text", "matched_phrase_ids", "label 1", "review_status"]
OLD = "Viên uống hỗ trợ giảm đau xương khớp"
SPOKEN = "cây này điều trị xoang rất là hiệu quả luôn các bạn nhé"


def fake_vllm(claims):
    body = json.dumps({"choices": [{"message": {"content": json.dumps({"claims": claims})}}]}).encode()
    return mock.patch("ai.stage3.claim_decomposer.urlopen", side_effect=lambda *a, **k: contextlib.closing(io.BytesIO(body)))


class AugmentClaimsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        with (self.dir / "sheet.csv").open("w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerows([
                HEADER,
                ["1", "p1", "IN_SCOPE", "", "C1", "post_text", "general_health_claim", OLD, "", "COMPLIANT", "reviewed"],
                ["2", "p2", "OUT_OF_SCOPE", "", "C1", "post_text", "", "Tuyển nhân viên", "", "", ""],
            ])
        self.write("posts.jsonl", [
            {"post_id": "p1", "post_text": OLD + "\nSản phẩm chữa khỏi hẳn bệnh đau dạ dày", "media_path": "a.mp4"},
            {"post_id": "p2", "post_text": "Thuốc chữa khỏi hẳn bệnh tiểu đường"},
        ])
        self.write("asr.jsonl", [{"post_id": "p1", "asr_status": "ok", "asr_text": SPOKEN, "audio_seconds": 5.0}])

    def write(self, name, rows):
        (self.dir / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    def run_cli(self, command, *extra):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return ac.main([command, "--sheet", str(self.dir / "sheet.csv"), "--posts", str(self.dir / "posts.jsonl"),
                            "--asr-jsonl", str(self.dir / "asr.jsonl"), *extra])

    def output(self):
        with (self.dir / "new.csv").open(encoding="utf-8-sig", newline="") as f:
            return list(csv.reader(f))

    def test_only_new_in_scope_claims_are_exported_in_sheet_layout(self):
        llm = [
            {"claim_text": "Cây này điều trị xoang hiệu quả", "claim_source": "post_text",
             "claim_type": "medical_treatment", "source_quote": "điều trị xoang rất là hiệu quả"},
            {"claim_text": "Được Bộ Y tế chứng nhận an toàn", "claim_source": "asr_text",
             "claim_type": "authority_certification", "source_quote": "Bộ Y tế chứng nhận"},
        ]
        with fake_vllm(llm):
            self.assertEqual(self.run_cli("claims", "--out-csv", str(self.dir / "new.csv")), 0)
        header, *rows = self.output()
        self.assertEqual(header, HEADER)
        self.assertEqual([r[1] for r in rows], ["p1", "p1"])
        self.assertEqual([r[4] for r in rows], ["C2", "C3"])
        self.assertEqual([r[5] for r in rows], ["post_text", "asr_text"])  # nguồn thật, không theo lời model
        self.assertIn("đau dạ dày", rows[0][7])
        self.assertTrue(all(r[9] == "" and r[10] == "unreviewed" for r in rows))

    def test_new_transcript_invalidates_cached_post(self):
        self.write("asr.jsonl", [])
        with fake_vllm([]) as urlopen:
            self.run_cli("claims", "--out-csv", str(self.dir / "new.csv"))
            first = urlopen.call_count
            self.run_cli("claims", "--out-csv", str(self.dir / "new.csv"))
            self.assertEqual(urlopen.call_count, first)
            self.write("asr.jsonl", [{"post_id": "p1", "asr_status": "ok", "asr_text": SPOKEN, "audio_seconds": 5.0}])
            self.run_cli("claims", "--out-csv", str(self.dir / "new.csv"))
            self.assertGreater(urlopen.call_count, first)

    def test_asr_resumes_and_retries_errors(self):
        (self.dir / "asr.jsonl").write_text('{"post_id": "p2", "asr_status": "skipped_no_video", "asr_text": "", '
                                            '"audio_seconds": 0.0}\n{"post_id": "p1", "asr_', encoding="utf-8")
        bad = {"asr_text": "", "audio_seconds": 0.0, "asr_status": "error", "asr_error": "x"}
        good = {"asr_text": SPOKEN, "audio_seconds": 5.0, "asr_status": "ok"}
        with mock.patch.object(ac, "run_asr_for_post", side_effect=[bad, good]) as run:
            self.assertEqual(self.run_cli("asr", "--whisper-model-dir", "m"), 1)
            self.assertEqual(self.run_cli("asr", "--whisper-model-dir", "m"), 0)
            self.assertEqual(self.run_cli("asr", "--whisper-model-dir", "m"), 0)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(ac.read_jsonl(self.dir / "asr.jsonl")["p1"]["asr_text"], SPOKEN)

    def test_polish_drops_noise_and_fixes_type(self):
        def run(text):
            return ac.polish({"claim_text": text, "claim_type": "compliance_disclaimer", "matched_phrase_ids": []})
        for noise in ("Giá 139k cho 2 hộp 60 gói", "Mua 4 tặng 2", "Vị thanh mát, nhẹ dịu, không đắng",
                      ".14mg loét dạ dày, tá tràng.", "Chiết xuất rễ mẫu đơn (Paeonia Albiflora Root Extract).",
                      "Đau thắt lưng dữ dội có thể là dấu hiệu của bệnh thận.",
                      "Nồng độ testosterone suy giảm một đến hai phần trăm mỗi năm"):
            self.assertIsNone(run(noise), noise)
        for claim in ("Hoàn toàn tự nhiên, an toàn cho gan thận", "Bổ thận, tráng dương, mạnh gân cốt.",
                      "Nồng độ testosterone tự nhiên tăng gấp bốn phẩy bốn lần so với bình thường",
                      "Giúp giảm triệu chứng của bệnh thận", "Mua 2 hộp chữa khỏi hẳn đau dạ dày"):
            self.assertNotIn(run(claim)["claim_type"], ("compliance_disclaimer",), claim)

    def test_most_useful_prefers_risky_then_spoken_claims(self):
        def claim(kind, source):
            return {"claim_type": kind, "claim_source": source}
        plain, spoken = claim("general_health_claim", "post_text"), claim("general_health_claim", "asr_text")
        risky = claim("medical_treatment", "ocr_text")
        self.assertEqual(ac.most_useful([plain, spoken, risky], 2), [spoken, risky])

    def test_chunks_cover_long_unpunctuated_transcript(self):
        words = [f"từ{i}" for i in range(2000)]
        parts = ac.chunks(" ".join(words))
        self.assertTrue(all(len(p) <= ac.CHUNK_CHARS for p in parts))
        self.assertEqual({w for p in parts for w in p.split()}, set(words))

    def test_truncated_llm_json_splits_chunk(self):
        def fake(asr_text, **_):
            if len(asr_text.split()) > 40:
                raise json.JSONDecodeError("cut", "", 0)
            return [{"claim_text": asr_text, "source_quote": asr_text[:200], "claim_source": "asr_text"}]
        snapshot = mock.Mock(replacements={})
        with mock.patch.object(ac, "decompose_claims", side_effect=lambda post_text, **k: fake(**k)), \
                mock.patch.object(ac, "normalize", side_effect=lambda t, _: t):
            self.assertEqual(len(ac.llm_claims(" ".join(["abc"] * 80), "asr_text", snapshot, {})), 2)


if __name__ == "__main__":
    unittest.main()
