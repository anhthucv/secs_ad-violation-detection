import unittest
from pathlib import Path

from streaming.normalization import normalize, obfuscated, validate_replacements


class NormalizationTests(unittest.TestCase):
    def setUp(self):
        self.words = validate_replacements({"ko": "không", "dc": "được"})

    def test_unicode_and_line_breaks(self):
        self.assertEqual(normalize("ＫＯ  được\nＴiếng Việt 👩‍🔬", self.words),
                         "KHÔNG  được\nTiếng Việt 👩‍🔬")

    def test_preserves_boundaries(self):
        self.assertEqual(normalize("coko ko_2 kô ko! (dc)", self.words),
                         "coko ko_2 kô không! (được)")

    def test_idempotent_preserves_case_and_empty(self):
        for text in ("Ko DC", "Tiếng Việt\n", "", "　", "👩‍🔬"):
            with self.subTest(text=text):
                once = normalize(text, self.words)
                self.assertEqual(normalize(once, self.words), once)
        self.assertEqual(normalize("Ko DC", self.words), "Không ĐƯỢC")

    def test_rejects_chains_and_duplicate_tokens(self):
        for rules in ({"ko": "dc", "dc": "được"}, {"ko": "không", "ＫＯ": "không"}, {"": "sai"},
                      {"x": "ı", "i": "khác"}):
            with self.subTest(rules=rules), self.assertRaises(ValueError):
                validate_replacements(rules)

    def test_flags_dotted_evasion_but_not_abbreviations_or_links(self):
        for text in ("Diệt V.I KH.U Ẩ.N tận gốc", "t.r.ị m.ụ.n", "C.a.m k.ế.t khỏi", "đau x.ương kh.ớp"):
            with self.subTest(text=text):
                self.assertTrue(obfuscated(text))
        for text in ("ThS.BS An tại TP.HCM, Q.Gò Vấp", "tr.ị mụn", "xem fb.me/a.b và shop@a.vn", "v1.2.3 ok",
                     "App A.I làm video A.I"):
            with self.subTest(text=text):
                self.assertFalse(obfuscated(text))


class PhraseTests(unittest.TestCase):
    def test_matches_unicode_punctuation_whitespace_and_overlap(self):
        from streaming.phrases import compile_phrases, match_phrases

        text = "GIẢM cân\n  cấp tốc, giảm cân; siêugiảm cân, 100%."
        patterns = compile_phrases([
            {"id": "full", "text": "giảm cân cấp tốc"},
            {"id": "short", "text": "giảm cân"},
            {"id": "percent", "text": "100%"},
        ])
        matches = match_phrases(text, patterns)
        self.assertEqual([m["phrase_id"] for m in matches], ["short", "full", "short", "percent"])
        self.assertEqual(matches[1]["text"], "GIẢM cân\n  cấp tốc")
        for match in matches:
            self.assertEqual(text[match["start"]:match["end"]], match["text"])

    def test_combining_mark_and_overlap_same_pattern(self):
        from streaming.phrases import compile_phrases, match_phrases

        patterns = compile_phrases([{"id": "overlap", "text": "a a"}])
        self.assertEqual([m["start"] for m in match_phrases("a a a", patterns)], [0, 2])
        self.assertEqual(match_phrases("a a\u0301", patterns), [])
        self.assertEqual(match_phrases("", patterns), [])

    def test_rejects_bad_dictionary_and_limits_matches(self):
        from streaming.phrases import compile_phrases, match_phrases

        with self.assertRaises(ValueError):
            compile_phrases([{"id": "same", "text": "a"}, {"id": "same", "text": "b"}])
        patterns = compile_phrases([{"id": "single", "text": "a"}])
        with self.assertRaisesRegex(ValueError, "limit"):
            match_phrases("a " * 1_001, patterns)
        with self.assertRaisesRegex(ValueError, "input limit"):
            match_phrases("x" * 65_537, patterns)


class SnapshotTests(unittest.TestCase):
    def test_rejects_escaped_surrogates_in_snapshot_fields(self):
        import json

        from streaming.dictionary import parse_snapshot

        for replacement, phrase_id, text in (
            ("\ud800", "p", "demo"),
            ("không", "\ud800", "demo"),
            ("không", "p", "\ud800"),
        ):
            payload = json.dumps({
                "version": "v1",
                "teencode": {"ko": replacement},
                "phrases": [{"id": phrase_id, "text": text}],
            }).encode("utf-8")
            with self.subTest(replacement=replacement, phrase_id=phrase_id, text=text):
                with self.assertRaisesRegex(ValueError, "valid UTF-8"):
                    parse_snapshot(payload)

    def test_demo_does_not_rename_vitamin_k(self):
        from streaming.dictionary import file_payload, parse_snapshot

        snapshot = parse_snapshot(file_payload(Path("streaming/dictionaries/demo.json")))
        self.assertEqual(normalize("ko chứa vitamin K", snapshot.replacements), "không chứa vitamin K")

    def test_snapshot_version_and_size_validation(self):
        from streaming.dictionary import MAX_BYTES, parse_snapshot

        payload = b'{"version":"v1","teencode":{},"phrases":[{"id":"x","text":"demo"}]}'
        self.assertEqual(parse_snapshot(payload, "v1").version, "v1")
        with self.assertRaisesRegex(ValueError, "version"):
            parse_snapshot(payload, "v2")
        with self.assertRaisesRegex(ValueError, "too large"):
            parse_snapshot(b"x" * (MAX_BYTES + 1))
        with self.assertRaisesRegex(ValueError, "requires"):
            parse_snapshot(b"[]")
