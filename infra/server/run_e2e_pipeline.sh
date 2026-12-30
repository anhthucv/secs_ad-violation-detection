#!/usr/bin/env bash
# Wrapper to run VietRegGuard E2E Pipeline Bridge (Spark Parquet -> Stage 3 -> S5+S6 -> Backend).
# Usage:
#   PARQUET_INPUT=/path/to/spark_parquet BACKEND_URL=http://127.0.0.1:8080 bash infra/server/run_e2e_pipeline.sh
#   POSTS_JSONL=data/pilot_100/pilot_100_posts.jsonl LLM_BACKEND=gemini bash infra/server/run_e2e_pipeline.sh
set -euo pipefail

cd "$(dirname "$0")/../.."
if [ -f .env ]; then
    set -a
    # Strip optional Windows CRLF when .env was edited on Windows
    eval "$(sed 's/\r$//' .env)"
    set +a
fi

WORK_DIR=${WORK_DIR:-ai/outputs/e2e_run}
ROUTES=${ROUTES:-candidate}
STAGE3_BACKEND=${STAGE3_BACKEND:-vllm}
LLM_BACKEND=${LLM_BACKEND:-vllm}
VLLM_BASE_URL=${VLLM_BASE_URL:-http://127.0.0.1:8000/v1}
VLLM_MODEL=${VLLM_MODEL:-Qwen/Qwen2.5-7B-Instruct-AWQ}
GEMINI_MODEL=${GEMINI_MODEL:-gemini-2.5-flash}
RAG_URL=${RAG_URL:-http://127.0.0.1:8010}
VERIFY_DB=${VERIFY_DB:-1}
RESUME=${RESUME:-1}

mkdir -p "$WORK_DIR"
LOG_FILE="$WORK_DIR/e2e_run.log"

cmd=(python -m ai.e2e_pipeline run --work-dir "$WORK_DIR" --routes "$ROUTES" --stage3-backend "$STAGE3_BACKEND" --llm-backend "$LLM_BACKEND" --vllm-base-url "$VLLM_BASE_URL" --vllm-model "$VLLM_MODEL" --gemini-model "$GEMINI_MODEL" --rag-url "$RAG_URL")

if [ -n "${PARQUET_INPUT:-}" ]; then
    cmd+=(--parquet-input "$PARQUET_INPUT")
elif [ -n "${POSTS_JSONL:-}" ]; then
    cmd+=(--posts-jsonl "$POSTS_JSONL")
else
    echo "error: set either PARQUET_INPUT or POSTS_JSONL" >&2
    exit 2
fi

if [ -n "${POST_ID:-}" ]; then
    cmd+=(--post-id "$POST_ID")
fi
if [ -n "${LIMIT:-}" ]; then
    cmd+=(--limit "$LIMIT")
fi
if [ -n "${TIER_A_BUNDLE:-}" ]; then
    cmd+=(--tier-a-bundle "$TIER_A_BUNDLE")
fi
if [ -n "${GEMINI_API_KEY:-}" ]; then
    cmd+=(--gemini-api-key "$GEMINI_API_KEY")
fi
if [ -n "${BACKEND_URL:-}" ]; then
    cmd+=(--backend-url "$BACKEND_URL")
    if [ "$VERIFY_DB" = "1" ]; then
        cmd+=(--verify-db)
    fi
fi
if [ "$RESUME" = "1" ]; then
    cmd+=(--resume)
fi
if [ -n "${EXTRA_ARGS:-}" ]; then
    # shellcheck disable=SC2206
    extra_arr=($EXTRA_ARGS)
    cmd+=("${extra_arr[@]}")
fi

echo "=== VietRegGuard E2E Pipeline ===" | tee "$LOG_FILE"
echo "WORK_DIR=$WORK_DIR | STAGE3_BACKEND=$STAGE3_BACKEND | LLM_BACKEND=$LLM_BACKEND | RAG_URL=$RAG_URL | BACKEND_URL=${BACKEND_URL:-<dry-run>}" | tee -a "$LOG_FILE"
"${cmd[@]}" 2>&1 | tee -a "$LOG_FILE"
