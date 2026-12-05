#!/usr/bin/env bash
# Build the React app and place it where FastAPI serves static files from.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "$ROOT/frontend"
npm ci --no-audit --no-fund
npm run build

rm -rf "$ROOT/backend/app/static"
cp -R "$ROOT/frontend/dist" "$ROOT/backend/app/static"
echo "Frontend copied to backend/app/static"
