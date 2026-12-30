#!/usr/bin/env bash
set -euo pipefail

# N4 End-to-End Guardrail verification runner on GPU server.
#
# Env overrides:
#   GPU_ID=1
#   LIMIT=25
#   TIER_A_BUNDLE=/mnt/hdd2/trung/projects/new_users/Nghia/models/phobert-tier-a-v1.0.0
#   VLLM_BASE_URL=http://127.0.0.1:8000/v1
#   VLLM_MODEL=Qwen/Qwen2.5-7B-Instruct-AWQ
#   QDRANT_URL=http://127.0.0.1:6333
#   INPUT_JSONL=data/gold_1000/splits_70_15_15/test.jsonl
#   OUT_DIR=ai/outputs/n4_guardrail_audit

GPU_ID="${GPU_ID:-1}"
LIMIT="${LIMIT:-25}"
TIER_A_BUNDLE="${TIER_A_BUNDLE:-/mnt/hdd2/trung/projects/new_users/Nghia/models/phobert-tier-a-v1.0.0}"
VLLM_BASE_URL="${VLLM_BASE_URL:-http://127.0.0.1:8000/v1}"
VLLM_MODEL="${VLLM_MODEL:-Qwen/Qwen2.5-7B-Instruct-AWQ}"
QDRANT_URL="${QDRANT_URL:-http://127.0.0.1:6333}"
INPUT_JSONL="${INPUT_JSONL:-data/gold_1000/splits_70_15_15/test.jsonl}"
OUT_DIR="${OUT_DIR:-ai/outputs/n4_guardrail_audit}"

export CUDA_VISIBLE_DEVICES="$GPU_ID"

echo "=== [1/3] Running deterministic Guardrail suite (6 scenarios) ==="
python -m ai.stage6.verify_guardrail --mode suite --out-dir "${OUT_DIR}_suite"
cat "${OUT_DIR}_suite/guardrail_audit_report.md"

echo "=== [2/3] Checking vLLM & optional Qdrant health ==="
if ! curl -fsS -o /dev/null "${VLLM_BASE_URL%/}/models" 2>/dev/null; then
  echo "vLLM is not reachable at ${VLLM_BASE_URL}. Start it first with: bash infra/server/start_vllm.sh" >&2
  exit 1
fi
QDRANT_ARG=()
if curl -fsS -o /dev/null "${QDRANT_URL}/readyz" 2>/dev/null; then
  echo "Qdrant healthy at ${QDRANT_URL}; enabling dense semantic retrieval."
  QDRANT_ARG=(--qdrant-url "${QDRANT_URL}" --embed-device cuda)
else
  echo "[INFO] Qdrant not reachable at ${QDRANT_URL}; live run will use BM25 + KG fallback."
fi

echo "=== [3/3] Running live E2E Guardrail audit on ${LIMIT} claims ==="
python -m ai.stage6.verify_guardrail \
  --mode live \
  --input-jsonl "${INPUT_JSONL}" \
  --limit "${LIMIT}" \
  --tier-a-bundle "${TIER_A_BUNDLE}" \
  --vllm-base-url "${VLLM_BASE_URL}" \
  --vllm-model "${VLLM_MODEL}" \
  "${QDRANT_ARG[@]}" \
  --out-dir "${OUT_DIR}_live"

cat "${OUT_DIR}_live/guardrail_audit_report.md"
echo "=== DONE ==="
echo "Audit logs saved under: ${OUT_DIR}_suite/ and ${OUT_DIR}_live/"
