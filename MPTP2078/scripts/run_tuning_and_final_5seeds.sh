#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_ROOT="${DATA_ROOT:?Set DATA_ROOT to the MPTP2078 dataset directory}"
PROTOCOL="${PROTOCOL:-legacy_v72}"
PROVENANCE_MANIFEST="${PROVENANCE_MANIFEST:-}"
DEVICE="${DEVICE:-cuda}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-0}"
TUNING_ROOT="${TUNING_ROOT:-$PROJECT_ROOT/results_binary_tuning}"
FINAL_RESULTS_DIR="${FINAL_RESULTS_DIR:-$PROJECT_ROOT/results_binary_tuned_5seeds}"
TUNING_GRID="${TUNING_GRID:-$PROJECT_ROOT/protocols/binary_tuning_grid.json}"
COARSE_SEED="${COARSE_SEED:-314159}"
CONFIRM_SEEDS="${CONFIRM_SEEDS:-271828 161803 104729}"
COARSE_EPOCHS="${COARSE_EPOCHS:-60}"
CONFIRM_EPOCHS="${CONFIRM_EPOCHS:-120}"
TUNING_TOP_K="${TUNING_TOP_K:-2}"
FINAL_EPOCHS="${FINAL_EPOCHS:-200}"
RUN_FINAL="${RUN_FINAL:-1}"

TUNE_ARGS=(
  --data-root "$DATA_ROOT"
  --output-root "$TUNING_ROOT"
  --grid "$TUNING_GRID"
  --protocol "$PROTOCOL"
  --device "$DEVICE"
  --batch-size "$BATCH_SIZE"
  --num-workers "$NUM_WORKERS"
  --coarse-seed "$COARSE_SEED"
  --confirm-seeds "$CONFIRM_SEEDS"
  --coarse-epochs "$COARSE_EPOCHS"
  --confirm-epochs "$CONFIRM_EPOCHS"
  --top-k "$TUNING_TOP_K"
)
if [[ -n "$PROVENANCE_MANIFEST" ]]; then
  TUNE_ARGS+=(--provenance-manifest "$PROVENANCE_MANIFEST")
fi

"$PYTHON_BIN" tools/tune_hyperparameters.py "${TUNE_ARGS[@]}"

if [[ "$RUN_FINAL" != "1" ]]; then
  echo "[done] tuning only; selected configuration: $TUNING_ROOT/best_config.json"
  exit 0
fi

# shellcheck disable=SC1090
source "$TUNING_ROOT/best_config.env"
export RESULTS_DIR="$FINAL_RESULTS_DIR"
export EPOCHS="$FINAL_EPOCHS"
export BATCH_SIZE NUM_WORKERS PROTOCOL PROVENANCE_MANIFEST DEVICE
bash scripts/run_all_5seeds.sh

echo "[done] tuned five-seed results: $FINAL_RESULTS_DIR/aggregate"
