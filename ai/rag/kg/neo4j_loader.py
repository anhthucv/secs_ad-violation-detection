"""Neo4j write queries and an offline import plan for T16."""
import os
from urllib.parse import urlsplit

from .law import current_entries, digest, validate_triple

KEYS = {"LegalDocument": "id", "LawChunk": "revision_id", "LegalAssertion": "id",
        "ProductScope": "code", "AdvertisingPractice": "id", "Substance": "unii",
        "SubstanceName": "key", "SubstanceSource": "id", "StudiedUse": "key",
        "StudyEvidence": "id", "ClaimApplicability": "id", "T16Publication": "id"}

UPSERT_LAW = """
UNWIND $rows AS row
MERGE (doc:LegalDocument {id: row.doc.id})
SET doc += row.doc
MERGE (chunk:LawChunk {revision_id: row.chunk.revision_id})
SET chunk += row.chunk
MERGE (doc)-[:HAS_CHUNK]->(chunk)
MERGE (r:LegalAssertion {id: row.id})
SET r += row.assertion, r.active = true
MERGE (r)-[:SUPPORTED_BY]->(chunk)
MERGE (s:ProductScope {code: row.scope})
MERGE (r)-[:SUBJECT]->(s)
MERGE (p:AdvertisingPractice {id: row.practice_id})
SET p.text = row.practice
MERGE (r)-[:OBJECT]->(p)
"""
DEACTIVATE = """
UNWIND $rows AS row
MATCH (c:LawChunk {revision_id: row.revision})<-[:SUPPORTED_BY]-(r:LegalAssertion)
WHERE r.active = true AND NOT r.id IN row.keep
SET r.active = false
"""
UPSERT_SUBSTANCE = """
UNWIND $rows AS row
MERGE (s:Substance {unii: row.unii})
MERGE (src:SubstanceSource {id: row.source.id})
ON CREATE SET src += row.source, src.preferred_name = row.name, src.aliases = row.aliases
MERGE (s)-[:DESCRIBED_BY]->(src)
WITH s, src, row
UNWIND row.name_keys AS key
MERGE (n:SubstanceName {key: key})
MERGE (src)-[:RECORDS_NAME]->(n)
"""


UPSERT_STUDIES = """
UNWIND $rows AS row
MERGE (s:Substance {unii: row.unii})
MERGE (u:StudiedUse {key: row.use_key})
MERGE (e:StudyEvidence {id: row.id})
SET e += row, e.snapshot = $snapshot
MERGE (s)-[:HAS_EVIDENCE]->(e)
MERGE (e)-[:STUDIES_USE]->(u)
"""
UPSERT_CLAIMS = """
UNWIND $rows AS row
MATCH (a:LegalAssertion {id: row.assertion_id})
MATCH (a)-[:OBJECT]->(p:AdvertisingPractice)
MERGE (u:StudiedUse {key: row.use_key})
MERGE (c:ClaimApplicability {id: row.id})
SET c += row, c.snapshot = $snapshot
MERGE (s:ProductScope {code: row.scope})
MERGE (u)-[:HAS_APPLICABILITY]->(c)
MERGE (c)-[:APPLIES_IN]->(s)
MERGE (c)-[:CONCERNS]->(p)
MERGE (c)-[:HAS_LEGAL_BASIS]->(a)
"""


def plan(rows, state):
    retire = [{"revision": entry["revision"], "keep": []} for entry in state["retired"]]
    by_revision = []
    skipped = 0
    for entry in current_entries(rows, state):
        row = entry["source"]
        revision = entry["revision"]
        approved = {}
        skipped += sum(not proposal["history"] or proposal["history"][-1]["status"] != "APPROVED"
                       for proposal in (entry["proposals"] or {}).values())
        for proposal in (entry["proposals"] or {}).values():
            if not proposal["history"] or proposal["history"][-1]["status"] != "APPROVED":
                continue
            decision = proposal["history"][-1]
            if not decision["reviewer"].strip() or not decision["reviewed_at"]:
                raise ValueError("approved proposal lacks review metadata")
            triple = validate_triple(decision["triple"], row)
            identifier = digest([revision, triple])
            document = {key: row[key] for key in ("doc_id", "so_hieu", "kind", "effective_from")}
            document["id"] = digest(document)
            chunk = {key: value for key, value in row.items() if key != "index_text"}
            chunk.update(revision_id=revision, content_hash=entry["content_hash"])
            approved[identifier] = {"id": identifier, "doc": document, "chunk": chunk,
                                    "scope": triple["subject"], "practice": triple["object"],
                                    "practice_id": digest(triple["object"]),
                                    "assertion": {**decision["triple"], "status": "APPROVED",
                                                  **{key: decision[key] for key in
                                                     ("reviewer", "note", "reviewed_at")}}}
        by_revision.append(({"revision": revision, "keep": list(approved)}, list(approved.values())))
    seen = {item["revision"] for item, _ in by_revision}
    for identifier, entry in state["chunks"].items():
        if identifier in rows and entry["revision"] not in seen:
            retire.append({"revision": entry["revision"], "keep": []})
    summary = {"approved": sum(len(batch) for _, batch in by_revision), "skipped": skipped,
               "revisions_to_deactivate": len(retire)}
    return retire, by_revision, summary


def publication_token(law_rows, study_rows, legal, research, claims):
    from .law import source_hash

    return digest([
        sorted((key, source_hash(row)) for key, row in law_rows.items()),
        sorted((key, source_hash(row)) for key, row in study_rows.items()),
        sorted((item["id"], item["assertion"]) for _, batch in legal for item in batch),
        sorted(research, key=lambda item: item["id"]), sorted(claims, key=lambda item: item["id"]),
    ])


def write_graph(retired, legal, substances, *, batch_size=100, research=(), claims=(), snapshot=None):
    uri = os.environ.get("NEO4J_URI", "")
    parsed = urlsplit(uri)
    if (parsed.scheme != "bolt" or parsed.hostname not in ("127.0.0.1", "::1", "localhost")
            or parsed.username or parsed.password or not parsed.port or parsed.path or parsed.query or parsed.fragment):
        raise ValueError("set NEO4J_URI to the dedicated local Bolt host and port")
    password = os.environ.get("NEO4J_PASSWORD")
    if not password:
        raise ValueError("NEO4J_PASSWORD is required")
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    from neo4j import GraphDatabase
    from neo4j.exceptions import DriverError, Neo4jError

    def write(tx):
        if snapshot:
            # Acquire the publication-node lock before touching the snapshot.
            tx.run("MERGE (p:T16Publication {id: 'current'}) SET p.snapshot = $snapshot",
                   snapshot=snapshot).consume()
        for start in range(0, len(retired), batch_size):
            tx.run(DEACTIVATE, rows=retired[start:start + batch_size]).consume()
        for start in range(0, len(legal), batch_size):
            batch = legal[start:start + batch_size]
            tx.run(DEACTIVATE, rows=[item for item, _ in batch]).consume()
            assertions = [{**row, "assertion": {**row["assertion"], "snapshot": snapshot}}
                          for _, items in batch for row in items]
            tx.run(UPSERT_LAW, rows=assertions).consume()
        for query, rows in ((UPSERT_SUBSTANCE, substances), (UPSERT_STUDIES, research), (UPSERT_CLAIMS, claims)):
            for start in range(0, len(rows), batch_size):
                tx.run(query, rows=rows[start:start + batch_size], snapshot=snapshot).consume()

    auth = (os.environ.get("NEO4J_USER", "neo4j"), password)
    try:
        with GraphDatabase.driver(uri, auth=auth) as driver, driver.session(database="neo4j") as session:
            for label, key in KEYS.items():
                session.run(f"CREATE CONSTRAINT t16_{label}_{key} IF NOT EXISTS "
                            f"FOR (n:{label}) REQUIRE n.{key} IS UNIQUE").consume()
            for key in ("chunk_id", "doc_id"):
                session.run(f"CREATE INDEX t16_chunk_{key} IF NOT EXISTS FOR (n:LawChunk) ON (n.{key})").consume()
            session.execute_write(write)
    except (DriverError, Neo4jError) as exc:
        raise RuntimeError(f"Neo4j load failed ({type(exc).__name__}): {exc}") from None
