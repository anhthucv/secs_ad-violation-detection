#!/usr/bin/env bash
# Stop the vLLM server started by infra/server/start_vllm.sh.
set -euo pipefail

cd "$(dirname "$0")/../.."
if [ -f .env ]; then
    set -a
    eval "$(sed 's/\r$//' .env)"
    set +a
fi

: "${SE363_SERVICES_DIR:?set SE363_SERVICES_DIR in .env}"
pidfile="$SE363_SERVICES_DIR/run/vllm.pid"
if [ -f "$pidfile" ]; then
    pid=$(cat "$pidfile")
    if kill "$pid" 2>/dev/null; then
        echo "vllm stopped (pid $pid)"
    else
        echo "vllm was not running (stale pid $pid)"
    fi
    rm -f "$pidfile"
else
    echo "vllm pidfile not found: $pidfile"
fi
