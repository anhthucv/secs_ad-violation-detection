// Neo4j Browser examples. Set parameters to the values you are checking.
// :param snapshot => '<snapshot from the CLI using the current inputs and reviews>'
// :param scope => 'my_pham'
// :param chunk_id => 'luat-qc:d8:k11'
// :param doc_id => 'luat-qc'
// :param assertion_id => '<id from the previous query>'
// :param name_key => 'niacinamide'
// :param unii => '25X51I8RD4'
// :param phrase => '<part of an approved advertising practice>'

// Rules relevant to a category and their reviewable legal evidence.
MATCH (:T16Publication {id: 'current', snapshot: $snapshot})
MATCH (a:LegalAssertion)-[:SUBJECT]->(s:ProductScope),
      (a)-[:OBJECT]->(p:AdvertisingPractice),
      (a)-[:SUPPORTED_BY]->(c:LawChunk)
WHERE a.active AND a.status = 'APPROVED' AND a.snapshot = $snapshot AND s.code IN [$scope, 'chung']
RETURN a.id AS assertion_id, s.code, a.relation, p.text, a.condition, a.exception,
       c.doc_id, c.chunk_id, c.citation, a.quote
ORDER BY c.doc_id, c.chunk_id;

// Prohibitions and their qualifications.
MATCH (:T16Publication {id: 'current', snapshot: $snapshot})
MATCH (a:LegalAssertion)-[:OBJECT]->(p:AdvertisingPractice),
      (a)-[:SUPPORTED_BY]->(c:LawChunk)
WHERE a.active AND a.status = 'APPROVED' AND a.snapshot = $snapshot AND a.relation = 'PROHIBITS'
RETURN p.text, c.citation, c.doc_id, c.chunk_id, a.quote, a.condition, a.exception;

// Original evidence for one approved assertion.
MATCH (:T16Publication {id: 'current', snapshot: $snapshot})
MATCH (a:LegalAssertion {id: $assertion_id})-[:SUPPORTED_BY]->(c:LawChunk)<-[:HAS_CHUNK]-(d:LegalDocument)
WHERE a.active AND a.status = 'APPROVED' AND a.snapshot = $snapshot
RETURN d.so_hieu, c.dieu, c.khoan, c.diem AS diem, c.effective_from, c.amended_by,
       a.quote, c.text AS source_text, c.content_hash, a.reviewer, a.reviewed_at;

// Lookup across revisions by either T15 ID, with current assertions only.
MATCH (:T16Publication {id: 'current', snapshot: $snapshot})
MATCH (c:LawChunk)<-[:SUPPORTED_BY]-(a:LegalAssertion)
WHERE a.active AND a.status = 'APPROVED' AND a.snapshot = $snapshot AND (c.chunk_id = $chunk_id OR c.doc_id = $doc_id)
RETURN c.chunk_id, c.doc_id, c.citation, a.id, a.quote;

// Lookup by UNII or normalized alias, preserving external source provenance.
MATCH (s:Substance)-[:DESCRIBED_BY]->(src:SubstanceSource)-[:RECORDS_NAME]->(n:SubstanceName)
WHERE s.unii = $unii OR n.key = $name_key
RETURN DISTINCT s.unii, src.preferred_name, src.aliases, src.version, src.url, src.retrieved_at
ORDER BY src.retrieved_at DESC;

// Candidate lookup for a claim phrase, with scoped legal evidence for T17.
MATCH (:T16Publication {id: 'current', snapshot: $snapshot})
MATCH (a:LegalAssertion)-[:OBJECT]->(p:AdvertisingPractice),
      (a)-[:SUPPORTED_BY]->(c:LawChunk),
      (a)-[:SUBJECT]->(s:ProductScope)
WHERE a.active AND a.status = 'APPROVED' AND a.snapshot = $snapshot AND s.code IN [$scope, 'chung']
  AND toLower(p.text) CONTAINS toLower($phrase)
RETURN c.doc_id, c.chunk_id, c.citation, a.quote, a.condition, a.exception, a.relation
LIMIT 20;
