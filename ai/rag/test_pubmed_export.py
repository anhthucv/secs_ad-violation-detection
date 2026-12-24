import json
import unittest
from pathlib import Path

from ai.rag.pubmed_export import parse_articles, search_term

XML = b"""<?xml version="1.0"?><PubmedArticleSet>
<PubmedArticle><MedlineCitation><PMID>111</PMID><Article>
  <ArticleTitle>Glucosamine for <i>knee</i> osteoarthritis</ArticleTitle>
  <Abstract><AbstractText Label="OBJECTIVE">To assess   pain.</AbstractText>
            <AbstractText Label="RESULTS">No <b>significant</b> effect.</AbstractText></Abstract>
  <PublicationTypeList><PublicationType>Meta-Analysis</PublicationType>
                       <PublicationType>Retracted Publication</PublicationType></PublicationTypeList>
</Article></MedlineCitation></PubmedArticle>
<PubmedArticle><MedlineCitation><PMID>222</PMID><Article><ArticleTitle>No abstract</ArticleTitle>
</Article></MedlineCitation></PubmedArticle>
</PubmedArticleSet>"""


class PubmedExportTests(unittest.TestCase):
    def test_parse_keeps_section_labels_inline_markup_and_retraction(self):
        [row] = parse_articles(XML)
        self.assertEqual(row["pmid"], "111")
        self.assertEqual(row["title"], "Glucosamine for knee osteoarthritis")
        self.assertEqual(row["text"], "OBJECTIVE: To assess pain.\nRESULTS: No significant effect.")
        self.assertTrue(row["withdrawn"])

    def test_search_term_pairs_substance_with_use(self):
        term = search_term({"names": ["glucosamine"], "uses": ["osteoarthritis", "joint pain"]})
        self.assertTrue(term.startswith('("glucosamine"[tiab]) AND ("osteoarthritis"[tiab] OR "joint pain"[tiab]) AND'))

    def test_query_file_entries_are_complete(self):
        entries = json.loads(Path("ai/rag/data/pubmed_queries.json").read_text(encoding="utf-8"))
        pairs = [(e["substance"], e["use"]) for e in entries]
        self.assertEqual(len(pairs), len(set(pairs)))
        for entry in entries:
            self.assertTrue(entry["names"] and entry["uses"] and entry["vi"], entry["substance"])


if __name__ == "__main__":
    unittest.main()
