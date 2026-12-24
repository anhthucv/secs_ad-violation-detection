"""T15: tải abstract PubMed (meta-analysis, systematic review, RCT) theo cặp hoạt chất–công dụng, xuất JSONL cho T16.

Chạy từ thư mục gốc repo; ghi pubmed.jsonl và mapping.json cạnh nhau:
    python -m ai.rag.pubmed_export --out ../kg-work/pubmed.jsonl --email <email nhóm>
"""
import argparse
import hashlib
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
EVIDENCE = ("(meta-analysis[pt] OR systematic review[pt] OR randomized controlled trial[pt])"
            " AND humans[mh] AND hasabstract")
MAPPING = {key: key for key in ("pmid", "text", "doc_id", "chunk_id", "version", "withdrawn")}


def search_term(entry):
    def any_of(words):
        return "(" + " OR ".join(f'"{word}"[tiab]' for word in words) + ")"
    return f"{any_of(entry['names'])} AND {any_of(entry['uses'])} AND {EVIDENCE}"


def parse_articles(xml):
    """PubMed efetch XML -> dict mỗi bài có abstract; giữ nhãn mục (RESULTS:, CONCLUSIONS:) để LLM tách kết quả."""
    for article in ET.fromstring(xml).iter("PubmedArticle"):
        pmid = article.findtext("MedlineCitation/PMID")
        parts = []
        for node in article.iter("AbstractText"):
            text = " ".join("".join(node.itertext()).split())
            if text:
                parts.append(f"{node.get('Label')}: {text}" if node.get("Label") else text)
        if not pmid or not parts:
            continue
        title = article.find(".//ArticleTitle")
        types = sorted({node.text for node in article.iter("PublicationType") if node.text})
        yield {"pmid": pmid, "title": " ".join("".join(title.itertext()).split()) if title is not None else "",
               "text": "\n".join(parts), "publication_types": types,
               "withdrawn": "Retracted Publication" in types}


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--queries", type=Path, default=Path("ai/rag/data/pubmed_queries.json"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--retmax", type=int, default=15, help="số bài tối đa mỗi cặp hoạt chất–công dụng")
    ap.add_argument("--email", help="NCBI yêu cầu email liên hệ cho tool tự động")
    args = ap.parse_args(argv)

    common = {"db": "pubmed", "tool": "vietregguard"}
    if args.email:
        common["email"] = args.email
    if key := os.environ.get("NCBI_API_KEY"):
        common["api_key"] = key
    delay = 0.12 if "api_key" in common else 0.4  # NCBI: 3 request/giây, 10 nếu có API key

    def call(endpoint, **params):
        time.sleep(delay)
        with urlopen(EUTILS + endpoint + "?" + urlencode({**common, **params}), timeout=60) as response:
            return response.read()

    found = {}  # pmid -> các cặp đã tìm ra bài đó; một bài có thể khớp nhiều cặp
    for entry in json.loads(args.queries.read_text(encoding="utf-8")):
        reply = json.loads(call("esearch.fcgi", term=search_term(entry), retmax=args.retmax,
                                sort="relevance", retmode="json"))
        ids = reply["esearchresult"]["idlist"]
        print(f"{len(ids):3} {entry['substance']} / {entry['use']}")
        for pmid in ids:
            found.setdefault(pmid, []).append({"substance": entry["substance"], "use": entry["use"]})

    rows, pmids = [], sorted(found, key=int)
    for start in range(0, len(pmids), 100):
        xml = call("efetch.fcgi", id=",".join(pmids[start:start + 100]), rettype="abstract", retmode="xml")
        for article in parse_articles(xml):
            rows.append({**article, "doc_id": f"pubmed:{article['pmid']}", "chunk_id": article["pmid"],
                         "version": hashlib.sha256(article["text"].encode()).hexdigest(),
                         "queries": found[article["pmid"]]})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.out.parent / "mapping.json").write_text(json.dumps(MAPPING, indent=2) + "\n", encoding="utf-8")
    withdrawn = sum(row["withdrawn"] for row in rows)
    print(f"{len(rows)} abstract ({withdrawn} bị thu hồi) -> {args.out}; {len(pmids) - len(rows)} PMID không có abstract")
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
