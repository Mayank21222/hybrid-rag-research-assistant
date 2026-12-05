#!/usr/bin/env bash
# Refresh README screenshots from a running deployment.
#
#   bash scripts/refresh_screenshots.sh                    # public demo
#   BASE_URL=http://127.0.0.1:8000 bash scripts/refresh_screenshots.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/scripts/screenshots"

npm install --no-audit --no-fund
npx playwright install chromium

OUT_DIR="$ROOT/screenshots" node capture.mjs
