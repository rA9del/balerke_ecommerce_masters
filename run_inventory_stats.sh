#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

DATA_DIR="${DATA_DIR:-/Users/luckminator/Downloads}"
TEST_WEEKS="${TEST_WEEKS:-4}"
MIN_TRAIN_WEEKS="${MIN_TRAIN_WEEKS:-8}"
RUN_DIR="${RUN_DIR:-$SCRIPT_DIR/outputs/temporal_split_run}"
ARTIFACT_PATH="${ARTIFACT_PATH:-$SCRIPT_DIR/outputs/inventory_artifact.pkl}"
OUTPUT_PATH="${OUTPUT_PATH:-$SCRIPT_DIR/outputs/inventory_all_products.csv}"
SUMMARY_PATH="${SUMMARY_PATH:-$SCRIPT_DIR/outputs/inventory_all_products.summary.json}"
LEAD_TIME_WEEKS="${LEAD_TIME_WEEKS:-2}"
SERVICE_LEVEL="${SERVICE_LEVEL:-0.95}"
AS_OF_DATE="${AS_OF_DATE:-}"
CURRENT_STOCK="${CURRENT_STOCK:-}"
STOCK_COVERAGE_WEEKS="${STOCK_COVERAGE_WEEKS:-2.0}"
STOCK_DEMAND_BASIS="${STOCK_DEMAND_BASIS:-rolling_3_mean}"
BALERKE_N_JOBS="${BALERKE_N_JOBS:-2}"
OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-2}"

export BALERKE_N_JOBS OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMEXPR_NUM_THREADS

DATA_FILES=(
  "$DATA_DIR/2019-Oct.csv"
  "$DATA_DIR/2019-Nov.csv"
  "$DATA_DIR/2019-Dec.csv"
  "$DATA_DIR/2020-Jan.csv"
  "$DATA_DIR/2020-Feb.csv"
  "$DATA_DIR/2020-Mar.csv"
  "$DATA_DIR/2020-Apr.csv"
)

CMD=(python -m balerke.demand_forecasting.inventory_batch_cli
  --artifact-path "$ARTIFACT_PATH"
  --output-path "$OUTPUT_PATH"
  --summary-path "$SUMMARY_PATH"
  --lead-time-weeks "$LEAD_TIME_WEEKS"
  --service-level "$SERVICE_LEVEL"
)

ARTIFACT_IS_USABLE=0
if [[ -f "$ARTIFACT_PATH" ]]; then
  if python - <<PY >/dev/null 2>&1
from balerke.demand_forecasting.inventory import InventoryModelArtifacts
InventoryModelArtifacts.load(r"$ARTIFACT_PATH")
PY
  then
    ARTIFACT_IS_USABLE=1
  else
    echo "Artifact exists but could not be loaded: $ARTIFACT_PATH"
    echo "Falling back to retraining from RUN_DIR=$RUN_DIR"
  fi
else
  echo "Artifact not found at $ARTIFACT_PATH"
  echo "Falling back to retraining from RUN_DIR=$RUN_DIR"
fi

if [[ "$ARTIFACT_IS_USABLE" -ne 1 ]]; then
  CMD=(python -m balerke.demand_forecasting.inventory_batch_cli
    --run-dir "$RUN_DIR"
    --output-path "$OUTPUT_PATH"
    --summary-path "$SUMMARY_PATH"
    --lead-time-weeks "$LEAD_TIME_WEEKS"
    --service-level "$SERVICE_LEVEL"
    --test-weeks "$TEST_WEEKS"
    --min-train-weeks "$MIN_TRAIN_WEEKS"
  )
  for file in "${DATA_FILES[@]}"; do
    CMD+=(--data-file "$file")
  done
fi

if [[ -n "$AS_OF_DATE" ]]; then
  CMD+=(--as-of-date "$AS_OF_DATE")
fi

if [[ -n "$CURRENT_STOCK" ]]; then
  CMD+=(--current-stock "$CURRENT_STOCK")
else
  CMD+=(--stock-coverage-weeks "$STOCK_COVERAGE_WEEKS" --stock-demand-basis "$STOCK_DEMAND_BASIS")
fi

echo "Computing inventory recommendations for all products"
echo "Output CSV: $OUTPUT_PATH"
echo "Summary JSON: $SUMMARY_PATH"
echo "Thread cap: BALERKE_N_JOBS=$BALERKE_N_JOBS"
"${CMD[@]}"
