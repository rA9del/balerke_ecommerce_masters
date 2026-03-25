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

CMD=(python -m balerke.demand_forecasting.inventory_train_cli
  --artifact-path "$ARTIFACT_PATH"
  --run-dir "$RUN_DIR"
  --test-weeks "$TEST_WEEKS"
  --min-train-weeks "$MIN_TRAIN_WEEKS"
)

for file in "${DATA_FILES[@]}"; do
  CMD+=(--data-file "$file")
done

echo "Retraining inventory artifact from best config in: $RUN_DIR"
echo "Artifact: $ARTIFACT_PATH"
echo "Thread cap: BALERKE_N_JOBS=$BALERKE_N_JOBS"
"${CMD[@]}"
