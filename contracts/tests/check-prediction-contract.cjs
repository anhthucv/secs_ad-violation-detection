const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { checkRejectionReasons, jsonFiles, readJson } = require('./check-ajv-rejections.cjs');

const expectedRejections = {
  'confidence-above-one': ['/checks/0/confidence', 'maximum', { limit: 1 }],
  'confidence-below-zero': ['/checks/0/confidence', 'minimum', { limit: 0 }],
  'empty-evidence-text': ['/checks/0/evidence/0/text', 'minLength', { limit: 1 }],
  'error-check-with-confidence': ['/checks/1/confidence', 'false schema'],
  'error-missing-message': ['/error', 'required', { missingProperty: 'message' }],
  'failed-missing-error': ['', 'required', { missingProperty: 'error' }],
  'failed-with-check': ['/checks', 'maxItems', { limit: 0 }],
  'invalid-check-status': ['/checks/1/status', 'enum'],
  'invalid-check-type': ['/checks/0/type', 'enum'],
  'invalid-confidence-type': ['/checks/0/confidence', 'type', { type: 'number' }],
  'invalid-error-type': ['/error', 'type', { type: 'object' }],
  'invalid-evidence-array-type': ['/checks/0/evidence', 'type', { type: 'array' }],
  'invalid-evidence-item-type': ['/checks/0/evidence/0', 'type', { type: 'object' }],
  'invalid-evidence-label': ['/checks/0/evidence/0/label', 'enum'],
  'invalid-evidence-source': ['/checks/0/evidence/0/source', 'enum'],
  'invalid-field-name-type': ['/checks/0/evidence/0/field_name', 'type', { type: 'string' }],
  'invalid-inference-status': ['/inference_status', 'enum'],
  'invalid-model-version-type': ['/model_version', 'type', { type: 'string' }],
  'invalid-processing-time-type': ['/processing_time_ms', 'type', { type: 'number' }],
  'invalid-reason-type': ['/checks/0/reason', 'type', { type: 'string' }],
  'invalid-reference-url-type': ['/checks/0/evidence/0/reference_url', 'type', { type: 'string' }],
  'invalid-regulation-reference-type': ['/checks/0/evidence/0/regulation_reference', 'type', { type: 'string' }],
  'missing-source-event-id': ['', 'required', { missingProperty: 'source_event_id' }],
  'negative-processing-time': ['/processing_time_ms', 'minimum', { limit: 0 }],
  'partial-all-checks-completed': ['/checks', 'contains', {}, '#/allOf/1/then/properties/checks/allOf/1/contains'],
  'partial-duplicate-check-type': ['/checks', 'not'],
  'partial-missing-error-check': ['/checks', 'contains', {}, '#/allOf/1/then/properties/checks/allOf/1/contains'],
  'partial-only-error-checks': ['/checks', 'contains', {}, '#/allOf/1/then/properties/checks/allOf/0/contains'],
  'processed-at-invalid-calendar-date': ['/processed_at', 'format', { format: 'date-time' }],
  'processed-at-missing-timezone': ['/processed_at', 'format', { format: 'date-time' }],
  'relative-reference-url': ['/checks/0/evidence/0/reference_url', 'format', { format: 'uri' }],
  'success-duplicate-check-type': ['/checks', 'contains', {}, '#/definitions/containsExaggeratedClaim/contains'],
  'success-missing-check': ['/checks', 'minItems', { limit: 3 }],
  'success-with-error-check': ['/checks/1/status', 'not'],
  'success-with-event-error': ['/error', 'false schema'],
  'unknown-check-field': ['/checks/0', 'additionalProperties', { additionalProperty: 'label' }],
  'unknown-error-field': ['/error', 'additionalProperties', { additionalProperty: 'details' }],
  'unknown-event-field': ['', 'additionalProperties', { additionalProperty: 'metadata' }],
  'unknown-evidence-field': ['/checks/0/evidence/0', 'additionalProperties', { additionalProperty: 'excerpt' }],
  'wrong-schema-version': ['/schema_version', 'const', { allowedValue: '0.1.0' }],
};

function checkEvidenceSources(checks, post, file) {
  for (const check of checks) {
    for (const { source, text } of check.evidence) {
      const context = `${file}: ${check.type}`;
      switch (source) {
        case 'post_text':
          assert.ok(post.post_text.normalize('NFC').includes(text.normalize('NFC')),
            `${context}: post_text evidence must quote the source post`);
          break;
        case 'ocr_text':
          assert.ok(post.media_items.some(({ type }) => type === 'image' || type === 'video'),
            `${context}: ocr_text evidence requires source image or video`);
          break;
        case 'transcript_text':
          assert.ok(post.media_items.some(({ type }) => type === 'video'),
            `${context}: transcript_text evidence requires source video`);
          break;
      }
    }
  }
}

function checkExampleLinks() {
  const postEvents = new Map();
  for (const file of jsonFiles('examples')) {
    const post = readJson(file);
    assert.ok(Array.isArray(post.media_items), `${file}: source Post Event requires media_items`);
    assert.ok(!postEvents.has(post.event_id), `${file}: repeated Post Event ID ${post.event_id}`);
    postEvents.set(post.event_id, post);
  }

  function checkPredictionLink(file) {
    const { event_id, source_event_id, post_id, replay_run_id, checks } = readJson(file);
    assert.ok(postEvents.has(source_event_id), `${file}: unknown source_event_id ${source_event_id}`);
    const post = postEvents.get(source_event_id);
    assert.equal(post_id, post.post_id, `${file}: source post_id mismatch`);
    assert.equal(replay_run_id, post.replay_run_id, `${file}: source replay_run_id mismatch`);
    assert.ok(!postEvents.has(event_id), `${file}: Prediction Event must have its own event_id`);
    checkEvidenceSources(checks, post, file);
    return event_id;
  }

  const seenExamples = new Set();
  const exampleFiles = jsonFiles('examples/prediction');
  const fixtureFiles = jsonFiles('tests/valid-prediction');
  // Valid fixtures are alternate payloads for the same event, so only examples need unique IDs.
  for (const file of exampleFiles) {
    const event_id = checkPredictionLink(file);
    assert.ok(!seenExamples.has(event_id), `${file}: repeated Prediction Event ID ${event_id}`);
    seenExamples.add(event_id);
  }
  fixtureFiles.forEach(checkPredictionLink);
  console.log(`Post Event links and evidence sources checked for ${exampleFiles.length} prediction examples and ${fixtureFiles.length} valid fixtures.`);
}

checkRejectionReasons('tests/invalid-prediction', expectedRejections, readFileSync(0, 'utf8'));
checkExampleLinks();
