"""Legal-Medical Knowledge Graph store (T16) supporting in-memory lookup and optional Neo4j Cypher sync."""

from __future__ import annotations

import json
import os
import unicodedata
from pathlib import Path
from typing import Any

DEFAULT_KG_PATH = Path(__file__).resolve().parent / "data" / "kg_triples.json"


def _norm(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").casefold()


class LegalKnowledgeGraph:
    """Curated legal-medical triples mapping claims & active ingredients to exact VN law chunk IDs."""

    def __init__(self, triples_path: Path = DEFAULT_KG_PATH) -> None:
        self.triples_path = Path(triples_path)
        if not self.triples_path.is_file():
            raise FileNotFoundError(f"KG triples file not found: {self.triples_path}")
        self.triples: list[dict[str, Any]] = json.loads(self.triples_path.read_text(encoding="utf-8"))

    def query_triples(
        self,
        claim_text: str,
        *,
        product_scope: str | None = None,
        limit: int = 4,
    ) -> list[dict[str, Any]]:
        norm_claim = _norm(claim_text)
        scored: list[tuple[int, dict[str, Any]]] = []
        for t in self.triples:
            hits = [kw for kw in t.get("keywords", []) if _norm(kw) in norm_claim]
            if not hits:
                continue
            score = len(hits) * 10
            if product_scope and t.get("product_scope") in (product_scope, "chung"):
                score += 5
            scored.append((score, {**t, "matched_keywords": hits}))

        scored.sort(key=lambda item: (-item[0], item[1]["triple_id"]))
        return [item[1] for item in scored[:limit]]

    def sync_to_neo4j(
        self,
        *,
        uri: str | None = None,
        user: str | None = None,
        password: str | None = None,
    ) -> int:
        """Optional synchronization of curated triples to Neo4j graph DB (`T16`)."""
        from neo4j import GraphDatabase  # type: ignore[import-not-found]

        resolved_uri = (uri or os.environ.get("NEO4J_URI") or "bolt://127.0.0.1:7687").strip()
        resolved_user = (user or os.environ.get("NEO4J_USER") or "neo4j").strip()
        resolved_pwd = (password or os.environ.get("NEO4J_PASSWORD") or "").strip()

        driver = GraphDatabase.driver(resolved_uri, auth=(resolved_user, resolved_pwd))
        cypher = (
            "MERGE (s:LegalConcept {name: $subject}) "
            "MERGE (o:LegalRule {name: $object, triple_id: $triple_id}) "
            "SET o.rule_summary = $rule_summary, o.product_scope = $product_scope, o.cited_chunk_ids = $cited_chunk_ids "
            "MERGE (s)-[r:GOVERNED_BY {type: $relation}]->(o)"
        )
        with driver.session() as session:
            for t in self.triples:
                session.run(
                    cypher,
                    subject=t["subject"],
                    object=t["object"],
                    triple_id=t["triple_id"],
                    relation=t["relation"],
                    rule_summary=t.get("rule_summary", ""),
                    product_scope=t.get("product_scope", "chung"),
                    cited_chunk_ids=t.get("cited_chunk_ids", []),
                )
        driver.close()
        return len(self.triples)
