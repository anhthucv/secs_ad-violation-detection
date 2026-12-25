"""Tests for the claim annotation tool: storage, merge, Kappa and the Streamlit save flow."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset.annotation_tool import pack, store  # noqa: E402

HEADER = ["sample_no", "post_url", "post_id", "platform", "product_category", "domain", "media_uri", "post_text_preview",
          "ocr_text_preview", "post_scope", "claim_id", "claim_source", "claim_type", "claim_text", "label 1", "annotation_reason"]


def row(no, pid, cid, text, scope="IN_SCOPE"):
    return [no, "https://x.test", pid, "facebookads", "da_lieu", "", "", "xem trước", "", scope, cid, "post_text",
            "", text, "COMPLIANT", "lý do của máy"]


def record(pid, scope="IN_SCOPE", added=(), **labels):
    return {"post_id": pid, "blind": True, "post_scope": scope, "missing_warning": "na", "added": list(added),
            "labels": {k: {"label": v, "annotation_reason": "", "regulation_reference": ""} for k, v in labels.items()}}


class AnnotationToolTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.data, self.notes = self.dir / "data.jsonl", self.dir / "annotations"
        self.write_sheet([row("2", "p2", "C1", "claim hai"), row("1", "p1", "C1", "claim một"), row("1", "p1", "C2", "claim khác"),
                          row("3", "p3", "C1", "máy đo", "OUT_OF_SCOPE")])

    def write_sheet(self, rows):
        sheet, posts, asr = self.dir / "sheet.csv", self.dir / "posts.jsonl", self.dir / "asr.jsonl"
        with sheet.open("w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerows([HEADER, *rows])
        posts.write_text("".join(json.dumps({"post_id": r[2], "post_text": "toàn văn"}) + "\n" for r in rows), encoding="utf-8")
        asr.write_text(json.dumps({"post_id": "p1", "asr_text": "lời nói"}) + "\n", encoding="utf-8")
        with mock.patch("builtins.print"):
            pack.main(["--sheet", str(sheet), "--posts", str(posts), "--asr-jsonl", str(asr), "--out", str(self.data)])

    def merge(self):
        out = self.dir / "out.csv"
        with mock.patch("builtins.print") as printed:
            store.main(["--data", str(self.data), "--annotations", str(self.notes), "--out", str(out)])
        with out.open(encoding="utf-8-sig", newline="") as f:
            return json.loads(printed.call_args[0][0]), {(r["post_id"], r["claim_id"]): r for r in csv.DictReader(f)}

    def test_tasks_keep_human_scope_and_separate_machine_labels(self):
        tasks = store.read_jsonl(self.data)
        self.assertEqual(list(tasks), ["p1", "p2", "p3"])
        self.assertEqual([t["post_scope"] for t in tasks.values()], ["IN_SCOPE", "IN_SCOPE", "OUT_OF_SCOPE"])
        self.assertEqual([bool(store.problems(t, None)) for t in tasks.values()], [True, True, False])
        self.assertEqual([tasks["p1"][c] for c in ("post_text", "ocr_text", "asr_text")], ["toàn văn", "", "lời nói"])
        claim = tasks["p1"]["claims"][0]
        self.assertNotIn("label", claim)
        self.assertEqual((claim["machine"]["label"], claim["machine"]["annotation_reason"]), ("COMPLIANT", "lý do của máy"))

    def test_kappa_ignores_posts_reviewed_with_machine_hints(self):
        tasks = store.read_jsonl(self.data)
        full = record("p1", C1="NEI", C2="NEI")
        done = {"Phuoc": {"p1": full}, "Thu": {"p1": {**full, "blind": False}}}
        self.assertEqual(store.agreement(tasks, done)["Phuoc-Thu"]["claims"], 0)

    def test_late_claims_reopen_finished_post(self):
        done = record("p1", C1="NEI", C2="COMPLIANT")
        self.assertEqual(store.problems(store.read_jsonl(self.data)["p1"], done), [])
        self.write_sheet([row("1", "p1", c, t) for c, t in (("C1", "claim một"), ("C2", "claim khác"), ("C2", "claim khác"),
                                                            ("C3", "claim từ ASR"))])
        task = store.read_jsonl(self.data)["p1"]
        self.assertEqual([c["claim_id"] for c in task["claims"]], ["C1", "C2", "C3"])
        self.assertIn("C3", store.problems(task, done)[0])

    def test_merge_majority_conflict_and_added_claims(self):
        extra = {"claim_text": "Chữa  khỏi hẳn", "claim_source": "asr_text", "label": "PROHIBITED_MEDICAL_CLAIM", "annotation_reason": ""}
        store.save_annotation(self.notes, "Phuoc", record("p1", C1="NEI", C2="NEI"))
        store.save_annotation(self.notes, "Phuoc", record("p1", added=[extra], C1="NEI", C2="COMPLIANT"))  # bản sau thắng
        store.save_annotation(self.notes, "Thu", record("p1", added=[{**extra, "claim_text": "chữa khỏi hẳn"}],
                                                        C1="COMPLIANT", C2="COMPLIANT"))
        store.save_annotation(self.notes, "Nghia", record("p1", C1="NEI"))  # chưa xong nên không tính
        summary, rows = self.merge()
        self.assertEqual(summary["posts_done"], {"Nghia": 0, "Phuoc": 1, "Thu": 1})
        self.assertEqual((rows["p1", "C1"]["label"], rows["p1", "C1"]["review_status"]), ("", "conflict"))
        self.assertEqual((rows["p1", "C2"]["label"], rows["p1", "C2"]["review_status"]), ("COMPLIANT", "reviewed"))
        self.assertEqual(rows["p1", "C3"]["label"], "PROHIBITED_MEDICAL_CLAIM")
        self.assertNotIn(("p1", "C4"), rows)
        self.assertEqual((rows["p2", "C1"]["label"], rows["p2", "C1"]["review_status"]), ("", "unreviewed"))
        self.assertEqual([rows["p3", "C1"][c] for c in ("post_scope", "label", "review_status")], ["OUT_OF_SCOPE", "", "reviewed"])
        self.assertEqual(rows["p2", "C1"]["label_Phuoc"], "")  # nhãn máy chưa ai duyệt không lọt vào kết quả
        self.assertEqual(summary["agreement"]["Phuoc-Thu"]["claims"], 2)

    def test_kappa(self):
        self.assertEqual(store.cohen_kappa([("a", "a")] * 20 + [("a", "b")] * 5 + [("b", "a")] * 10 + [("b", "b")] * 15), 0.4)
        self.assertIsNone(store.cohen_kappa([]))

    def test_assignments_reject_overlap(self):
        path = self.dir / "assignments.json"
        path.write_text(json.dumps({"shared": [1, 5], "Nghia": [5, 9], "Phuoc": [10, 11], "Thu": [12, 13]}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "chồng nhau ở bài 5"):
            store.load_assignments(path)

    def test_committed_assignments_cover_all_posts(self):
        ranges = sorted(store.load_assignments(store.DATA_DIR / "assignments.json").values())
        self.assertEqual([n for low, high in ranges for n in range(low, high + 1)], list(range(1, 1001)))

    def test_rejects_unknown_annotator(self):
        with self.assertRaises(ValueError):
            store.save_annotation(self.notes, "../x", record("p1"))

    def test_app_saves_and_moves_on(self):
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            self.skipTest("streamlit chưa cài")
        plan = self.dir / "assignments.json"
        plan.write_text(json.dumps({"shared": [2, 2], "Nghia": [10, 11], "Phuoc": [1, 1], "Thu": [12, 13]}), encoding="utf-8")
        argv = ["app.py", "--data", str(self.data), "--annotations", str(self.notes), "--assignments", str(plan)]
        with mock.patch.object(sys, "argv", argv):
            app = AppTest.from_file(str(REPO_ROOT / "dataset/annotation_tool/app.py"), default_timeout=30).run()
            app.sidebar.selectbox[0].select("Phuoc").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["pid"], "p2")
            self.assertIsNone(app.main.radio[2].value)  # phần chung: ẩn nhãn máy
            app.sidebar.radio[0].set_value("Phuoc").run()
            self.assertEqual(app.session_state["pid"], "p1")
            self.assertEqual([r.value for r in app.main.radio], ["IN_SCOPE", None, "COMPLIANT", "COMPLIANT"])  # duyệt nhanh
            app.main.radio[2].set_value("NEI")
            next(b for b in app.button if b.label == "Lưu và sang bài kế").click().run()
            self.assertIn("missing_warning", app.error[0].value)
            app.main.radio[1].set_value("na")
            next(b for b in app.button if b.label == "Lưu và sang bài kế").click().run()
            self.assertFalse(app.exception)
        saved = store.load_annotations(self.notes, "Phuoc")["p1"]
        self.assertEqual((saved["labels"]["C1"]["label"], saved["labels"]["C2"]["label"], saved["blind"]), ("NEI", "COMPLIANT", False))
        self.assertEqual(store.problems(store.read_jsonl(self.data)["p1"], saved), [])


if __name__ == "__main__":
    unittest.main()
