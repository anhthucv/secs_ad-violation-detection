#!/usr/bin/env bash
# Start MinIO and Qdrant on the shared server, which has no Docker. Both listen on 127.0.0.1
# only; laptops reach them through SSH tunnels. Safe to rerun: running services are left alone.
set -euo pipefail
QDRANT_VERSION=v1.20.4  # same as infra/compose.storage.yaml

cd "$(dirname "$0")/../.."
set -a; . ./.env; set +a
: "${SE363_SERVICES_DIR:?set SE363_SERVICES_DIR in .env}"
: "${MINIO_ROOT_USER:?set MINIO_ROOT_USER in .env}" "${MINIO_ROOT_PASSWORD:?set MINIO_ROOT_PASSWORD in .env}"
dir=$SE363_SERVICES_DIR
mkdir -p "$dir/bin" "$dir/run" "$dir/log" "$dir/minio" "$dir/qdrant"

[ -x "$dir/bin/minio" ] || { echo "Missing $dir/bin/minio: run infra/server/build_minio.sh first" >&2; exit 1; }
if [ ! -x "$dir/bin/qdrant" ]; then
    # The gnu build needs GLIBC 2.43; the static musl build runs on older server distributions.
    curl -fsSL "https://github.com/qdrant/qdrant/releases/download/$QDRANT_VERSION/qdrant-x86_64-unknown-linux-musl.tar.gz" \
        | tar -xz -C "$dir/bin" qdrant
fi

start() {  # start NAME HEALTH_URL COMMAND...
    local name=$1 health=$2
    shift 2
    if [ -f "$dir/run/$name.pid" ] && kill -0 "$(cat "$dir/run/$name.pid")" 2>/dev/null; then
        echo "$name already running (pid $(cat "$dir/run/$name.pid"))"
    else
        (cd "$dir/$name" || exit; nohup "$@" >>"$dir/log/$name.log" 2>&1 & echo $! >"$dir/run/$name.pid")
        echo "$name started (pid $(cat "$dir/run/$name.pid"), log $dir/log/$name.log)"
    fi
    for _ in $(seq 30); do
        curl -fsS -o /dev/null "$health" 2>/dev/null && { echo "$name healthy: $health"; return; }
        sleep 1
    done
    echo "$name is not healthy after 30s, see $dir/log/$name.log" >&2
    return 1
}

start minio "http://127.0.0.1:${MINIO_HOST_PORT:-9000}/minio/health/live" \
    "$dir/bin/minio" server "$dir/minio/data" \
    --address "127.0.0.1:${MINIO_HOST_PORT:-9000}" --console-address "127.0.0.1:${MINIO_CONSOLE_HOST_PORT:-9001}"

QDRANT__SERVICE__HOST=127.0.0.1 \
QDRANT__SERVICE__HTTP_PORT=${QDRANT_HOST_PORT:-6333} \
QDRANT__SERVICE__GRPC_PORT=${QDRANT_GRPC_HOST_PORT:-6334} \
QDRANT__STORAGE__STORAGE_PATH=$dir/qdrant/storage \
QDRANT__STORAGE__SNAPSHOTS_PATH=$dir/qdrant/snapshots \
QDRANT__TELEMETRY_DISABLED=true \
    start qdrant "http://127.0.0.1:${QDRANT_HOST_PORT:-6333}/readyz" "$dir/bin/qdrant"
