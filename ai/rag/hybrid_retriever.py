"""Stage 4 Hybrid Legal Retriever (T17 / N2).

Combines ONLY the Vietnamese legal knowledge base (`law_chunks.jsonl`, 83 chunks):
- Pure-Python Okapi BM25 lexical retrieval
- Optional Qdrant dense semantic retrieval with `BAAI/bge-m3` (`T15`)
- Curated Legal Knowledge Graph triples (`kg_triples.json`, 8 rules, `T16`)

Zero-arg `HybridLegalRetriever()` stays 100% offline/fast (BM25 + KG only) for
unit tests and environments without Qdrant or GPU embedding models.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from ai.rag.kg_store import DEFAULT_KG_PATH, LegalKnowledgeGraph
from ai.rag.law_chunks import index_text

LOG = logging.getLogger(__name__)

DEFAULT_CHUNKS_PATH = Path(__file__).resolve().parent / "data" / "law_chunks.jsonl"
DEFAULT_COLLECTION = "legal_chunks"
DEFAULT_EMBED_MODEL = "BAAI/bge-m3"
VALID_MODES: tuple[str, ...] = ("bm25_only", "dense_only", "single_rag", "dual_rag")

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
        if not q_tokens or not self.docs:
            return []
        scores: list[tuple[int, float]] = []
        for idx, doc in enumerate(self.docs):
            scope = doc.get("product_scope")
            if product_scope and product_scope != "chung" and scope is not None and scope not in (product_scope, "chung"):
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


def _format_source_tag(channels: list[str]) -> str:
    if not channels:
        return "default_core"
    if len(channels) == 1:
        only = channels[0]
        if only == "kg":
            return "kg_graph"
        return only
    return "+".join(channels)


class HybridLegalRetriever:
    """Supports `bm25_only`, `dense_only`, `single_rag` (BM25+Dense), and `dual_rag` (+KG)."""

    def __init__(
        self,
        *,
        chunks_path: Path = DEFAULT_CHUNKS_PATH,
        kg_path: Path = DEFAULT_KG_PATH,
        qdrant_url: str | None = None,
        qdrant_path: Path | str | None = None,
        qdrant_collection: str = DEFAULT_COLLECTION,
        embed_model: str = DEFAULT_EMBED_MODEL,
        embed_device: str = "cpu",
        qdrant_client: Any = None,
        encoder: Any = None,
    ) -> None:
        self.chunks_path = Path(chunks_path)
        if not self.chunks_path.is_file():
            raise FileNotFoundError(f"Law chunks file not found: {self.chunks_path}")
        self.chunks = [
            json.loads(line)
            for line in self.chunks_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.chunk_by_id = {c["chunk_id"]: c for c in self.chunks}
        self.bm25 = BM25Index(self.chunks)
        self.kg = LegalKnowledgeGraph(kg_path)

        self.qdrant_url = (qdrant_url or "").strip() or None
        self.qdrant_path = Path(qdrant_path) if qdrant_path else None
        self.qdrant_collection = qdrant_collection
        self.embed_model = embed_model
        self.embed_device = embed_device
        self._qdrant_client = qdrant_client
        self._encoder = encoder
        self._qdrant_init_attempted = qdrant_client is not None
        self._encoder_init_attempted = encoder is not None
        self.qdrant_last_error: str | None = None

    @property
    def qdrant_configured(self) -> bool:
        return bool(self._qdrant_client is not None or self.qdrant_url or self.qdrant_path)

    def _ensure_qdrant_client(self) -> Any | None:
        if self._qdrant_client is not None:
            return self._qdrant_client
        if not (self.qdrant_url or self.qdrant_path):
            return None
        if self._qdrant_init_attempted:
            return None
        self._qdrant_init_attempted = True
        try:
            from qdrant_client import QdrantClient

            client = (
                QdrantClient(url=self.qdrant_url, timeout=10)
                if self.qdrant_url
                else QdrantClient(path=str(self.qdrant_path))
            )
            if not client.collection_exists(self.qdrant_collection):
                self.qdrant_last_error = f"missing_collection:{self.qdrant_collection}"
                LOG.warning("Qdrant collection %r does not exist; falling back to BM25/KG.", self.qdrant_collection)
                return None
            self._qdrant_client = client
            self.qdrant_last_error = None
            return client
        except Exception as exc:  # noqa: BLE001
            self.qdrant_last_error = f"{type(exc).__name__}: {exc}"
            LOG.warning("Qdrant connection failed (%s); falling back to BM25/KG.", self.qdrant_last_error)
            return None

    def _ensure_encoder(self) -> Any | None:
        if self._encoder is not None:
            return self._encoder
        if self._encoder_init_attempted:
            return None
        self._encoder_init_attempted = True
        try:
            from ai.rag.index_laws import Encoder

            self._encoder = Encoder(self.embed_model, self.embed_device)
            return self._encoder
        except Exception as exc:  # noqa: BLE001
            self.qdrant_last_error = f"encoder_error:{type(exc).__name__}: {exc}"
            LOG.warning("Failed to load embedding encoder (%s); falling back to BM25/KG.", self.qdrant_last_error)
            return None

    def _search_qdrant(
        self,
        query: str,
        *,
        product_scope: str | None = None,
        top_k: int = 5,
    ) -> list[tuple[str, float]]:
        client = self._ensure_qdrant_client()
        if client is None:
            return []
        encoder = self._ensure_encoder()
        if encoder is None:
            return []
        try:
            from qdrant_client import models
            from ai.rag.index_laws import scope_filter

            q_filter = scope_filter(models, product_scope)
            vector = encoder.encode([index_text(query)])[0]
            vec_list = vector.tolist() if hasattr(vector, "tolist") else list(vector)
            response = client.query_points(
                self.qdrant_collection,
                query=vec_list,
                limit=top_k,
                query_filter=q_filter,
                with_payload=True,
            )
            hits: list[tuple[str, float]] = []
            for pt in getattr(response, "points", response):
                payload = getattr(pt, "payload", None) or {}
                cid = str(payload.get("chunk_id") or "")
                if cid in self.chunk_by_id:
                    hits.append((cid, float(getattr(pt, "score", 0.0))))
            self.qdrant_last_error = None
            return hits
        except Exception as exc:  # noqa: BLE001
            self.qdrant_last_error = f"{type(exc).__name__}: {exc}"
            LOG.warning("Qdrant search failed (%s); falling back to BM25/KG.", self.qdrant_last_error)
            return []

    def health_status(self) -> dict[str, Any]:
        qdrant_connected = False
        if self.qdrant_configured:
            if self._qdrant_client is not None:
                try:
                    qdrant_connected = bool(self._qdrant_client.collection_exists(self.qdrant_collection))
                except Exception as exc:  # noqa: BLE001
                    self.qdrant_last_error = f"{type(exc).__name__}: {exc}"
            else:
                qdrant_connected = self._ensure_qdrant_client() is not None
        return {
            "chunks": len(self.chunks),
            "kg_triples": len(self.kg.triples),
            "qdrant_configured": self.qdrant_configured,
            "qdrant_connected": qdrant_connected,
            "qdrant_collection": self.qdrant_collection,
            "embed_model": self.embed_model,
            "qdrant_error": self.qdrant_last_error,
        }

    def retrieve(
        self,
        query: str,
        *,
        mode: str = "dual_rag",
        product_scope: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Retrieve top-k authoritative Vietnamese legal chunks & KG triples for a claim."""
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported retrieval mode {mode!r}; expected one of {VALID_MODES}")

        t0 = time.perf_counter()
        rrf_scores: dict[str, float] = {}
        channel_tags: dict[str, list[str]] = {}
        channels_used: list[str] = []

        def _add_hit(cid: str, weight: float, tag: str) -> None:
            if cid not in self.chunk_by_id:
                return
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + weight
            tags = channel_tags.setdefault(cid, [])
            if tag not in tags:
                tags.append(tag)

        # 1. BM25 lexical search
        if mode in ("bm25_only", "single_rag", "dual_rag"):
            bm25_hits = self.bm25.search(query, product_scope=product_scope, top_k=top_k)
            channels_used.append("bm25")
            for rank, (idx, _) in enumerate(bm25_hits, start=1):
                _add_hit(self.chunks[idx]["chunk_id"], 1.0 / (60.0 + rank), "bm25")

        # 2. Qdrant dense semantic search (optional; gracefully degrades if unavailable)
        if mode in ("dense_only", "single_rag", "dual_rag") and self.qdrant_configured:
            dense_hits = self._search_qdrant(query, product_scope=product_scope, top_k=top_k)
            if dense_hits:
                channels_used.append("dense")
                for rank, (cid, _) in enumerate(dense_hits, start=1):
                    _add_hit(cid, 1.1 / (60.0 + rank), "dense")
            elif mode == "dense_only":
                bm25_hits = self.bm25.search(query, product_scope=product_scope, top_k=top_k)
                channels_used.append("bm25_fallback")
                for rank, (idx, _) in enumerate(bm25_hits, start=1):
                    _add_hit(self.chunks[idx]["chunk_id"], 1.0 / (60.0 + rank), "bm25")

        # 3. Legal Knowledge Graph triples
        matched_triples: list[dict[str, Any]] = []
        if mode == "dual_rag":
            matched_triples = self.kg.query_triples(query, product_scope=product_scope, limit=3)
            channels_used.append("kg")
            for tr in matched_triples:
                for rank_boost, cid in enumerate(tr.get("cited_chunk_ids", []), start=1):
                    _add_hit(cid, 1.2 / (60.0 + rank_boost), "kg")

        ranked_ids = sorted(rrf_scores, key=lambda cid: (-rrf_scores[cid], cid))[:top_k]
        # Fallback to core NĐ15/Luật QC chunks if query contains no known keywords
        if not ranked_ids:
            fallback_ids = ["nd-15-2018:d27:k2", "luat-qc:d8:k9", "nd-87-2026:d71:k4"][:top_k]
            ranked_ids = [cid for cid in fallback_ids if cid in self.chunk_by_id]
            for cid in ranked_ids:
                channel_tags[cid] = []

        evidences: list[dict[str, Any]] = []
        for cid in ranked_ids:
            c = self.chunk_by_id[cid]
            evidences.append(
                {
                    "doc_id": cid,
                    "so_hieu": c.get("so_hieu"),
                    "citation": c.get("citation"),
                    "dieu_title": c.get("dieu_title"),
                    "product_scope": c.get("product_scope"),
                    "source": _format_source_tag(channel_tags.get(cid, [])),
                    "score": round(rrf_scores.get(cid, 0.0), 6),
                    "text": c.get("index_text") or c.get("text") or "",
                }
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "mode": mode,
            "query": query,
            "product_scope": product_scope,
            "channels_used": channels_used,
            "latency_ms": latency_ms,
            "triples": matched_triples,
            "evidences": evidences,
        }
