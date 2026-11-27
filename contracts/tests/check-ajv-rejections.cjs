const assert = require('node:assert/strict');
const { readFileSync, readdirSync } = require('node:fs');
const { join } = require('node:path');

function jsonFiles(directory) {
  return readdirSync(directory).filter(name => name.endsWith('.json')).sort()
    .map(name => join(directory, name));
}

function readJson(file) {
  return JSON.parse(readFileSync(file, 'utf8'));
}

function checkRejectionReasons(directory, expectedRejections, output) {
  const files = jsonFiles(directory);
  const expected = new Map(Object.entries(expectedRejections)
    .map(([name, diagnostic]) => [join(directory, `${name}.json`), diagnostic]));
  assert.deepEqual([...expected.keys()].sort(), files, 'Each invalid fixture must have an expected diagnostic');

  // Ajv CLI test --invalid --errors=line prints a status and a JSON array for each file.
  const lines = output.trim().split(/\r?\n/);
  assert.equal(lines.length, files.length * 2, 'Unexpected Ajv CLI diagnostic output');
  for (let index = 0; index < lines.length; index += 2) {
    const status = /^(.+\.json) passed test$/.exec(lines[index]);
    assert.ok(status, `Unexpected Ajv CLI status: ${lines[index]}`);
    const [, file] = status;
    assert.ok(expected.has(file), `Unexpected or repeated diagnostic: ${file}`);
    const [instancePath, keyword, params = {}, schemaPath] = expected.get(file);
    const diagnostics = JSON.parse(lines[index + 1]).filter(
      // Ajv reports the inner rejection and its propertyNames parent for one invalid key.
      diagnostic => diagnostic.schemaPath !== '#/propertyNames/not',
    );
    assert.equal(diagnostics.length, 1, `${file}: expected one primary diagnostic`);
    const [diagnostic] = diagnostics;
    assert.equal(diagnostic.instancePath, instancePath, `${file}: instance path`);
    assert.equal(diagnostic.keyword, keyword, `${file}: keyword`);
    if (schemaPath) assert.equal(diagnostic.schemaPath, schemaPath, `${file}: schema path`);
    for (const [key, value] of Object.entries(params)) {
      assert.deepEqual(diagnostic.params[key], value, `${file}: diagnostic parameter ${key}`);
    }
    console.log(`${file}: ${instancePath || '/'} ${keyword}`);
    expected.delete(file);
  }
  assert.equal(expected.size, 0, 'Missing Ajv CLI diagnostics');
}

module.exports = { checkRejectionReasons, jsonFiles, readJson };
