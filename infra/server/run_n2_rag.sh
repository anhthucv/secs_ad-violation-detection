#!/usr/bin/env bash
set -euo pipefail

# N2 Hybrid Legal RAG setup + evaluation runner on GPU server (83 law chunks + Qdrant BGE-M3 + KG).
#
# Env overrides:
#   QDRANT_URL=http://127.0.0.1:6333
#   GPU_ID=1
#   RAG_OUT_DIR=ai/outputs/n2_rag_eval

QDRANT_URL="${QDRANT_URL:-http://127.0.0.1:6333}"
GPU_ID="${GPU_ID:-1}"
RAG_OUT_DIR="${RAG_OUT_DIR:-ai/outputs/n2_rag_eval}"

export CUDA_VISIBLE_DEVICES="$GPU_ID"

echo "=== [1/3] Checking Qdrant health (${QDRANT_URL}) ==="
if ! curl -fsS -o /dev/null "${QDRANT_URL}/readyz" 2>/dev/null; then
  echo "Qdrant is not reachable at ${QDRANT_URL}. Start it first with: bash infra/server/start.sh" >&2
  exit 1
fi
echo "Qdrant healthy."

echo "=== [2/3] Indexing 83 Vietnamese legal chunks into Qdrant (BAAI/bge-m3) ==="
python -m ai.rag.index_laws --url "${QDRANT_URL}" --device cuda --check

echo "=== [3/3] Evaluating BM25 vs Dense vs Single-RAG vs Dual-RAG + FastAPI smoke test ==="
python -m ai.rag.eval_retrieval \
  --qdrant-url "${QDRANT_URL}" \
  --embed-device cuda \
  --out-dir "${RAG_OUT_DIR}"

echo ""
cat "${RAG_OUT_DIR}/rag_eval_report.md"

echo ""
echo "=== DONE ==="
echo "To run the live FastAPI Legal RAG server on port 8010:"
echo "  python -m ai.rag.service --host 127.0.0.1 --port 8010 --qdrant-url ${QDRANT_URL} --embed-device cuda"
