"""Stage 4 Hybrid Legal Retriever (T17): BM25 + optional Qdrant dense vectors + Legal KG (T16)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from ai.rag.kg_store import DEFAULT_KG_PATH, LegalKnowledgeGraph
from ai.rag.law_chunks import index_text

DEFAULT_CHUNKS_PATH = Path(__file__).resolve().parent / "data" / "law_chunks.jsonl"
_TOKEN_RE = re.compile(r"[0-9a-zA-Z\u00C0-\u1EFF]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(index_text(text).casefold())


class BM25Index:
    """Lightweight pure-Python Okapi BM25 index over Vietnamese legal chunks."""

    def __init__(self, docs: list[dict[str, Any]], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.doc_tokens = [_tokenize(d.get("index_text") or d.get("text") or "") for d in docs]
        self.doc_tfs = [Counter(toks) for toks in self.doc_tokens]
        self.doc_lens = [len(toks) for toks in self.doc_tokens]
        self.avg_len = (sum(self.doc_lens) / len(docs)) if docs else 1.0

        df: Counter[str] = Counter()
        for tf in self.doc_tfs:
            for tok in tf:
                df[tok] += 1
        n_docs = len(docs)
        self.idf = {
            tok: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }

    def search(self, query: str, *, product_scope: str | None = None, top_k: int = 5) -> list[tuple[int, float]]:
        q_tokens = _tokenize(query)
        scores: list[tuple[int, float]] = []
        for idx, doc in enumerate(self.docs):
            scope = doc.get("product_scope")
            if product_scope and product_scope != "chung" and scope not in (product_scope, "chung"):
                continue
            tf_map = self.doc_tfs[idx]
            dl = self.doc_lens[idx]
            s = 0.0
            for qt in q_tokens:
                if qt not in tf_map:
                    continue
                f = tf_map[qt]
                idf = self.idf.get(qt, 0.0)
                denom = f + self.k1 * (1.0 - self.b + self.b * dl / max(1.0, self.avg_len))
                s += idf * (f * (self.k1 + 1.0) / denom)
            if scope == product_scope and s > 0:
                s *= 1.15
            scores.append((idx, s))

        scores.sort(key=lambda item: (-item[1], item[0]))
        return [(idx, sc) for idx, sc in scores[:top_k] if sc > 0]


class HybridLegalRetriever:
    """Supports `single_rag` (BM25 + optional Qdrant) and `dual_rag` (+ Legal KG triples)."""

    def __init__(
        self,
        *,
        chunks_path: Path = DEFAULT_CHUNKS_PATH,
        kg_path: Path = DEFAULT_KG_PATH,
        qdrant_url: str | None = None,
    ) -> None:
        self.chunks_path = Path(chunks_path)
        if not self.chunks_path.is_file():
            raise FileNotFoundError(f"Law chunks file not found: {self.chunks_path}")
        self.chunks = [json.loads(l) for l in self.chunks_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.chunk_by_id = {c["chunk_id"]: c for c in self.chunks}
        self.bm25 = BM25Index(self.chunks)
        self.kg = LegalKnowledgeGraph(kg_path)
        self.qdrant_url = qdrant_url

    def retrieve(
        self,
        query: str,
        *,
        mode: str = "dual_rag",
        product_scope: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Retrieve top-k authoritative legal chunks & KG triples for a claim."""
        bm25_hits = self.bm25.search(query, product_scope=product_scope, top_k=top_k)

        rrf_scores: dict[str, float] = {}
        sources_by_id: dict[str, str] = {}
        for rank, (idx, _) in enumerate(bm25_hits, start=1):
            cid = self.chunks[idx]["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (60.0 + rank)
            sources_by_id[cid] = "bm25"

        matched_triples: list[dict[str, Any]] = []
        if mode == "dual_rag":
            matched_triples = self.kg.query_triples(query, product_scope=product_scope, limit=3)
            for tr in matched_triples:
                for rank_boost, cid in enumerate(tr.get("cited_chunk_ids", []), start=1):
                    if cid in self.chunk_by_id:
                        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.2 / (60.0 + rank_boost)
                        sources_by_id[cid] = (
                            "bm25+kg" if cid in sources_by_id else "kg_graph"
                        )

        ranked_ids = sorted(rrf_scores, key=lambda cid: (-rrf_scores[cid], cid))[:top_k]
        # Fallback to core NĐ15/Luật QC chunks if query contains no known keywords
        if not ranked_ids:
            fallback_ids = ["nd-15-2018:d27:k2", "luat-qc:d8:k9", "nd-87-2026:d71:k4"][:top_k]
            ranked_ids = [cid for cid in fallback_ids if cid in self.chunk_by_id]
            for cid in ranked_ids:
                sources_by_id[cid] = "default_core"

        evidences: list[dict[str, Any]] = []
        for cid in ranked_ids:
            c = self.chunk_by_id[cid]
            evidences.append({
                "doc_id": cid,
                "so_hieu": c.get("so_hieu"),
                "citation": c.get("citation"),
                "dieu_title": c.get("dieu_title"),
                "product_scope": c.get("product_scope"),
                "source": sources_by_id.get(cid, mode),
                "score": round(rrf_scores.get(cid, 0.0), 6),
                "text": c.get("index_text") or c.get("text") or "",
            })

        return {
            "mode": mode,
            "query": query,
            "product_scope": product_scope,
            "triples": matched_triples,
            "evidences": evidences,
        }
