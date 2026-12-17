#!/usr/bin/env bash
# Build MinIO without Docker or root, from the same commit as infra/Dockerfile.minio.
# Needs Go >= 1.24, e.g. conda create -p ~/envs/go -c conda-forge go && export PATH=~/envs/go/bin:$PATH
set -euo pipefail
MINIO_COMMIT=7aac2a2c5b7c882e68c1ce017d8256be2feea27f

cd "$(dirname "$0")/../.."
set -a; . ./.env; set +a
: "${SE363_SERVICES_DIR:?set SE363_SERVICES_DIR in .env}"
command -v go >/dev/null || { echo "Go >= 1.24 is required (see the comment at the top of this script)" >&2; exit 1; }

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
curl -fsSL "https://github.com/minio/minio/archive/$MINIO_COMMIT.tar.gz" | tar -xz -C "$work" --strip-components=1
mkdir -p "$SE363_SERVICES_DIR/bin"
(cd "$work" && CGO_ENABLED=0 go build -trimpath -o "$SE363_SERVICES_DIR/bin/minio" .)
"$SE363_SERVICES_DIR/bin/minio" --version
