import unittest
from pathlib import Path

from ai.asr.benchmark import media_file, summarize


def record(status, seconds, audio, text="x"):
    return {"status": status, "seconds": seconds, "audio_seconds": audio, "transcript_text": text}


class BenchmarkTests(unittest.TestCase):
    def test_media_file_accepts_windows_separators(self):
        self.assertEqual(media_file("data_claw", "data\\media\\a.mp4"), Path("data_claw/data/media/a.mp4"))
        self.assertEqual(media_file("data_claw", "data/media/a.mp4"), Path("data_claw/data/media/a.mp4"))

    def test_summary_ignores_errors_in_timing(self):
        stats = summarize([record("ok", 1.0, 10.0), record("ok", 3.0, 30.0, ""), record("error", 99.0, 0.0, None)])
        self.assertEqual((stats["posts"], stats["ok"], stats["errors"], stats["empty_transcript"]), (3, 2, 1, 1))
        self.assertEqual((stats["mean_s"], stats["p50_s"], stats["p95_s"], stats["rtf"]), (2.0, 3.0, 3.0, 0.1))

    def test_summary_without_successes(self):
        stats = summarize([record("error", 1.0, 0.0, None)])
        self.assertIsNone(stats["mean_s"])
        self.assertIsNone(stats["rtf"])


if __name__ == "__main__":
    unittest.main()
