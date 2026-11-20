#!/bin/sh
set -eu

cd "$(dirname "$0")/.."

run_ajv() {
  npx --yes --package=ajv-cli@5.0.0 --package=ajv-formats@3.0.1 \
    ajv "$@" --spec=draft7 --strict=true -c ajv-formats -s post-event.schema.json
}

run_ajv compile
run_ajv test --valid -d 'examples/minimal/*.json' -d 'examples/full/*.json'
run_ajv test --invalid -d 'tests/invalid/*.json'
