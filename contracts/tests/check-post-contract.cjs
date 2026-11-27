const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { checkRejectionReasons, jsonFiles, readJson } = require('./check-ajv-rejections.cjs');

const expectedRejections = {
  'empty-media-item-path': ['/media_items/2/path', 'minLength', { limit: 1 }],
  'ingested-at-missing-timezone': ['/ingested_at', 'format', { format: 'date-time' }],
  'invalid-content-type': ['/content_type', 'enum'],
  'invalid-media-item-data-type': ['/media_items/2', 'type', { type: 'object' }],
  'invalid-media-item-path-type': ['/media_items/2/path', 'type', { type: 'string' }],
  'invalid-media-item-type-value': ['/media_items/2/type', 'enum'],
  'invalid-media-items-type': ['/media_items', 'type', { type: 'array' }],
  'legacy-media-paths-alongside-media-items': ['', 'propertyNames', { propertyName: 'media_paths' }],
  'legacy-media-paths-only': ['', 'required', { missingProperty: 'media_items' }],
  'media-item-missing-path': ['/media_items/2', 'required', { missingProperty: 'path' }],
  'media-item-missing-type': ['/media_items/2', 'required', { missingProperty: 'type' }],
  'media-item-unexpected-field': ['/media_items/2', 'additionalProperties', { additionalProperty: 'mime_type' }],
  'missing-media-items': ['', 'required', { missingProperty: 'media_items' }],
  'missing-post-id': ['', 'required', { missingProperty: 'post_id' }],
  'mixed-empty-media-items': ['/media_items', 'contains', {}, '#/allOf/3/then/properties/media_items/allOf/0/contains'],
  'mixed-image-only': ['/media_items', 'contains', {}, '#/allOf/3/then/properties/media_items/allOf/1/contains'],
  'mixed-video-only': ['/media_items', 'contains', {}, '#/allOf/3/then/properties/media_items/allOf/0/contains'],
  'negative-interaction-count': ['/like_count', 'minimum', { limit: 0 }],
  'post-with-ground-truth-label': ['', 'propertyNames', { propertyName: 'label' }],
  'post-with-prediction-checks': ['', 'propertyNames', { propertyName: 'checks' }],
  'text-image-empty-media-items': ['/media_items', 'minItems', { limit: 1 }],
  'text-image-with-video': ['/media_items/1/type', 'const', { allowedValue: 'image' }],
  'text-nonempty-media-items': ['/media_items', 'maxItems', { limit: 0 }],
  'text-video-empty-media-items': ['/media_items', 'minItems', { limit: 1 }],
  'text-video-with-image': ['/media_items/1/type', 'const', { allowedValue: 'video' }],
  'wrong-schema-version': ['/schema_version', 'const', { allowedValue: '0.2.0' }],
};

checkRejectionReasons('tests/invalid', expectedRejections, readFileSync(0, 'utf8'));

const examples = jsonFiles('examples');
const declaredFields = new Set(Object.keys(readJson('post-event.schema.json').properties));
for (const file of examples) {
  const post = readJson(file);
  for (const field of Object.keys(post)) {
    assert.ok(declaredFields.has(field), `${file}: undeclared example field ${field}`);
  }
  for (const { path } of post.media_items) {
    assert.doesNotThrow(() => new URL(path), `${file}: invalid absolute media URI ${path}`);
  }
}
console.log(`Declared fields and media URI syntax checked for ${examples.length} Post Event examples.`);
