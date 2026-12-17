#!/usr/bin/env bash
# Stop the services started by infra/server/start.sh. Data directories are kept.
set -euo pipefail
cd "$(dirname "$0")/../.."
set -a; . ./.env; set +a
: "${SE363_SERVICES_DIR:?set SE363_SERVICES_DIR in .env}"

for pidfile in "$SE363_SERVICES_DIR"/run/*.pid; do
    [ -e "$pidfile" ] || continue
    name=$(basename "$pidfile" .pid)
    if kill "$(cat "$pidfile")" 2>/dev/null; then echo "$name stopped"; else echo "$name was not running"; fi
    rm -f "$pidfile"
done
