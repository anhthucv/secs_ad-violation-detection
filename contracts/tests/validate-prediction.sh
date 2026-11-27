#!/bin/sh
set -eu

cd "$(dirname "$0")/.."

run_ajv() {
  npx --yes --package=ajv-cli@5.0.0 --package=ajv-formats@3.0.1 \
    ajv "$@" --spec=draft7 --strict=true -c ajv-formats -s prediction-event.schema.json
}

run_ajv compile
run_ajv test --valid -d 'examples/prediction/*.json' -d 'tests/valid-prediction/*.json'
if ! diagnostics=$(run_ajv test --invalid --errors=line -d 'tests/invalid-prediction/*.json'); then
  printf '%s\n' "$diagnostics"
  exit 1
fi
printf '%s\n' "$diagnostics" | node tests/check-prediction-contract.cjs
