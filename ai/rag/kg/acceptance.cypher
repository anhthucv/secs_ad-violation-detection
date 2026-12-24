// Parameters from the current local inputs: $snapshot, $unii, $scope.
MATCH (:T16Publication {id: 'current', snapshot: $snapshot})
MATCH (s:Substance {unii: $unii})-[:HAS_EVIDENCE]->(study:StudyEvidence)-[:STUDIES_USE]->(u:StudiedUse)
MATCH (u)-[:HAS_APPLICABILITY]->(link:ClaimApplicability)-[:HAS_LEGAL_BASIS]->(law:LegalAssertion)
MATCH (link)-[:APPLIES_IN]->(scope:ProductScope)
MATCH (link)-[:CONCERNS]->(practice:AdvertisingPractice)<-[:OBJECT]-(law)
MATCH (law)-[:SUPPORTED_BY]->(chunk:LawChunk)<-[:HAS_CHUNK]-(document:LegalDocument)
WHERE study.snapshot = $snapshot AND link.snapshot = $snapshot AND law.snapshot = $snapshot
  AND study.status = 'APPROVED' AND link.status = 'APPROVED' AND law.status = 'APPROVED' AND law.active
  AND scope.code IN [$scope, 'chung']
CALL (s) {
    OPTIONAL MATCH (s)-[:DESCRIBED_BY]->(source:SubstanceSource)
    RETURN source.preferred_name AS preferred_name
    ORDER BY source.last_updated DESC, toInteger(source.version) DESC, source.retrieved_at DESC, source.id
    LIMIT 1
}
RETURN preferred_name AS substance_name, s.unii AS unii, study.use AS studied_use,
       study.pmid AS pmid, study.quote AS scientific_quote, study.stance AS stance,
       study.context AS context, study.version AS study_version, study.chunk_id AS study_chunk_id,
       study.status AS study_review, link.advertised_claim AS advertised_claim,
       practice.text AS advertising_practice, scope.code AS product_scope,
       law.relation AS legal_relation, document.so_hieu AS legal_document,
       chunk.doc_id AS legal_doc_id, chunk.chunk_id AS legal_chunk_id, chunk.citation AS citation,
       chunk.dieu AS article, chunk.khoan AS clause, chunk.diem AS point,
       law.quote AS legal_quote, link.condition AS condition, link.exception AS exception,
       link.status AS applicability_review, law.status AS legal_review
ORDER BY pmid, legal_chunk_id, stance;
