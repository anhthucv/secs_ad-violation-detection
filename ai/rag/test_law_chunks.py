import unittest

from ai.rag.law_chunks import chunks, html_lines, index_text, parse

PAGE = """<html><body><div class="content1">
<p>CHÍNH PHỦ</p><p>Chương I</p><p>QUY ĐỊNH CHUNG</p>
<p><b>Điều 3. Danh mục</b></p><p>1. Mỹ phẩm.</p><p>2. Thực phẩm.</p>
<p><b>Điều 8. Hành vi cấm [16]</b></p>
<p>1.[3] (được bãi bỏ)</p>
<p>2.[16] Quảng cáo có sử dụng từ ngữ “nhất”
   mà không có tài liệu chứng minh.</p>
<p>3. Chính phủ quy định chi tiết khoản này.</p>
<p><b>Điều 9. Mức phạt</b></p>
<p>1. Phạt tiền đối với một trong các hành vi sau đây:</p>
<p>a) %s</p><p>b) Dùng hình ảnh bác sỹ.</p>
<p>XÁC THỰC VĂN BẢN HỢP NHẤT</p><p>Điều 99. Không thuộc văn bản</p>
<p>[3] Khoản này được bãi bỏ theo Luật số 75/2025/QH15.</p>
<p>[16] Khoản này được sửa đổi theo Luật số 75/2025/QH15.</p>
</div><div class="content1"><p>Điều 8. English copy</p></div>
</body></html>""" % ("x" * 1300)

DOC = {"doc_id": "doc", "kind": "luat", "effective_from": "2026-01-01", "so_hieu": "Luật X",
       "articles": ("3", "8", "9"), "merge": ("3",), "skip": ("9:1:a",),
       "scope": {"9": "my_pham", "9:1:b": "thuc_pham"}}


class LawChunkTests(unittest.TestCase):
    def setUp(self):
        self.articles, self.notes = parse(html_lines(PAGE))
        self.rows = {r["chunk_id"]: r for r in chunks(DOC, self.articles, self.notes)}

    def test_index_text_moves_old_tone_marks_only_at_syllable_end(self):
        self.assertEqual(index_text("hoà bác sỹ khoản hoạt quý thuỷ"), "hòa bác sĩ khoản hoạt quý thủy")

    def test_parses_vietnamese_part_until_signature(self):
        self.assertEqual([a["dieu"] for a in self.articles], ["3", "8", "9"])
        self.assertEqual(self.notes["16"], "Khoản này được sửa đổi theo Luật số 75/2025/QH15.")

    def test_chunks_skip_repealed_and_delegation_and_mark_amendments(self):
        self.assertNotIn("doc:d8:k1", self.rows)
        self.assertNotIn("doc:d8:k3", self.rows)
        row = self.rows["doc:d8:k2"]
        self.assertEqual(row["text"], "Quảng cáo có sử dụng từ ngữ “nhất” mà không có tài liệu chứng minh.")
        self.assertEqual(row["amended_by"], ["75/2025/QH15"])

    def test_short_list_article_becomes_one_chunk(self):
        self.assertEqual(self.rows["doc:d3"]["text"], "1. Mỹ phẩm.\n2. Thực phẩm.")

    def test_long_clause_splits_by_point_with_its_lead(self):
        row = self.rows["doc:d9:k1:b"]
        self.assertEqual(row["text"], "Phạt tiền đối với một trong các hành vi sau đây:\nb) Dùng hình ảnh bác sỹ.")
        self.assertIn("bác sĩ", row["index_text"])
        self.assertEqual((row["product_scope"], row["citation"]), ("thuc_pham", "Điều 9 khoản 1 điểm b"))
        self.assertNotIn("doc:d9:k1:a", self.rows)

    def test_missing_article_fails(self):
        with self.assertRaisesRegex(ValueError, "không tìm thấy"):
            list(chunks({**DOC, "articles": ("8", "10")}, self.articles, self.notes))


if __name__ == "__main__":
    unittest.main()
