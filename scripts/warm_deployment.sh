#!/usr/bin/env bash
# Pre-warm a deployment after a release so the first visitor does not pay the
# full cold-start cost. Times out after ~2 minutes and reports the health state.
#
# The metadata routes only build the index. The final request runs a
# hybrid_rerank search so the cross-encoder is loaded too; otherwise the first
# visitor to pick the fourth mode pays its model download.
#
#   bash scripts/warm_deployment.sh
#   BASE_URL=http://127.0.0.1:8000 bash scripts/warm_deployment.sh
set -euo pipefail

BASE_URL="${BASE_URL:-https://hybrid-rag-research-assistant.vercel.app}"
BASE_URL="${BASE_URL%/}"

# hit <label> <curl args...>: retries three times and fails the script.
hit() {
  local label="$1"
  shift
  local code="000"
  for attempt in 1 2 3; do
    code=$(curl -s -o /tmp/rag-warm.json -w '%{http_code}' --max-time 120 "$@" || true)
    [ "$code" = "200" ] && break
    echo "  $label -> $code (attempt $attempt), retrying in 5s"
    sleep 5
  done
  if [ "$code" != "200" ]; then
    echo "Warm-up failed for $label (HTTP $code)"
    exit 1
  fi
  echo "  $label -> 200"
}

for path in /api/health /api/stats /api/config /api/demo; do
  hit "$path" "$BASE_URL$path"
done

hit "/api/search (hybrid_rerank)" \
  -X POST \
  -H 'Content-Type: application/json' \
  --data '{"query":"What is the detection range of the TS-999?","mode":"hybrid_rerank","top_k":3}' \
  "$BASE_URL/api/search"

echo "Warm: $BASE_URL"
