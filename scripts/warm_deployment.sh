#!/usr/bin/env bash
# Pre-warm a deployment after a release so the first visitor does not pay the
# full cold-start cost. Times out after ~2 minutes and reports the health state.
#
#   bash scripts/warm_deployment.sh
#   BASE_URL=http://127.0.0.1:8000 bash scripts/warm_deployment.sh
set -euo pipefail

BASE_URL="${BASE_URL:-https://hybrid-rag-research-assistant.vercel.app}"
BASE_URL="${BASE_URL%/}"

for path in /api/health /api/stats /api/config /api/demo; do
  code="000"
  for attempt in 1 2 3; do
    code=$(curl -s -o /tmp/rag-warm.json -w '%{http_code}' --max-time 120 "$BASE_URL$path" || true)
    [ "$code" = "200" ] && break
    echo "  $path -> $code (attempt $attempt), retrying in 5s"
    sleep 5
  done
  if [ "$code" != "200" ]; then
    echo "Warm-up failed for $path (HTTP $code)"
    exit 1
  fi
  echo "  $path -> 200"
done

echo "Warm: $BASE_URL"
