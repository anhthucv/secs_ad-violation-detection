#!/usr/bin/env bash
# Start the OpenAI-compatible vLLM server (Qwen2.5-7B-Instruct-AWQ) on the Docker-less GPU server.
# Listens on 127.0.0.1 only; safe to rerun: leaves a healthy running instance alone.
set -euo pipefail

cd "$(dirname "$0")/../.."
if [ -f .env ]; then
    set -a
    # Strip optional Windows CRLF when .env was edited on Windows
    eval "$(sed 's/\r$//' .env)"
    set +a
fi

: "${SE363_SERVICES_DIR:?set SE363_SERVICES_DIR in .env}"
dir=$SE363_SERVICES_DIR
mkdir -p "$dir/run" "$dir/log" "$dir/vllm"

VLLM_HOST=${VLLM_HOST:-127.0.0.1}
VLLM_PORT=${VLLM_PORT:-8000}
VLLM_MODEL=${VLLM_MODEL:-Qwen/Qwen2.5-7B-Instruct-AWQ}
VLLM_API_KEY=${VLLM_API_KEY:-EMPTY}
VLLM_GPU_MEMORY_UTILIZATION=${VLLM_GPU_MEMORY_UTILIZATION:-0.60}
VLLM_MAX_MODEL_LEN=${VLLM_MAX_MODEL_LEN:-4096}
VLLM_MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS:-8}
VLLM_PYTHON=${VLLM_PYTHON:-python}

if ! command -v "$VLLM_PYTHON" >/dev/null 2>&1; then
    echo "Python interpreter not found: $VLLM_PYTHON" >&2
    exit 1
fi

pidfile="$dir/run/vllm.pid"
logfile="$dir/log/vllm.log"
health_url="http://${VLLM_HOST}:${VLLM_PORT}/health"

if [ -f "$pidfile" ] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
    echo "vllm already running (pid $(cat "$pidfile"))"
else
    cmd=(
        "$VLLM_PYTHON" -m vllm.entrypoints.openai.api_server
        --model "$VLLM_MODEL"
        --host "$VLLM_HOST"
        --port "$VLLM_PORT"
        --gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION"
        --max-model-len "$VLLM_MAX_MODEL_LEN"
        --max-num-seqs "$VLLM_MAX_NUM_SEQS"
        --api-key "$VLLM_API_KEY"
    )
    if [ -n "${VLLM_EXTRA_ARGS:-}" ]; then
        # shellcheck disable=SC2206
        extra_args=($VLLM_EXTRA_ARGS)
        cmd+=("${extra_args[@]}")
    fi
    (
        cd "$dir/vllm" || exit 1
        if [ -n "${VLLM_CUDA_VISIBLE_DEVICES:-}" ]; then
            export CUDA_VISIBLE_DEVICES="$VLLM_CUDA_VISIBLE_DEVICES"
        fi
        nohup "${cmd[@]}" >>"$logfile" 2>&1 &
        echo $! >"$pidfile"
    )
    echo "vllm started (pid $(cat "$pidfile"), log $logfile)"
fi

for _ in $(seq 180); do
    if curl -fsS -o /dev/null "$health_url" 2>/dev/null; then
        echo "vllm healthy: $health_url (model=$VLLM_MODEL)"
        exit 0
    fi
    if [ -f "$pidfile" ] && ! kill -0 "$(cat "$pidfile")" 2>/dev/null; then
        echo "vllm exited prematurely; check $logfile" >&2
        tail -n 40 "$logfile" >&2 || true
        exit 1
    fi
    sleep 1
done

echo "vllm is not healthy after 180s, see $logfile" >&2
exit 1
