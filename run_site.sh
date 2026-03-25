#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

ARTIFACT_PATH="${ARTIFACT_PATH:-$SCRIPT_DIR/outputs/inventory_artifact.pkl}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"

echo "Starting local inventory site"
echo "Artifact: $ARTIFACT_PATH"
echo "URL: http://$HOST:$PORT"

python -m balerke.demand_forecasting.inventory_web \
  --artifact-path "$ARTIFACT_PATH" \
  --host "$HOST" \
  --port "$PORT"
