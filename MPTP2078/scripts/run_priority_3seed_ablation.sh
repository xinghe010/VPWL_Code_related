#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_ROOT="${DATA_ROOT:?Set DATA_ROOT to the frozen MPTP2078 dataset directory}"
DEVICE="${DEVICE:-cuda}"
FULL_RESULTS_ROOT="${FULL_RESULTS_ROOT:-$PROJECT_ROOT/results_binary_5seeds}"
ABLATION_ROOT="${ABLATION_ROOT:-$PROJECT_ROOT/results_binary_ablation_deadline_seed42}"
PRIORITY_SEEDS="${PRIORITY_SEEDS:-0 1 42}"
PRIORITY_MODES="${PRIORITY_MODES:-full similarity_only}"
EPOCHS="${EPOCHS:-200}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-0}"
PROTOCOL="${PROTOCOL:-legacy_v72}"
CONFIG_JSON="${CONFIG_JSON:-}"

# Reuses the complete seed-42 ablation and all existing full-model runs. The
# deadline default trains only seeds 0 and 1 for Similarity Only (two runs).
"$PYTHON_BIN" tools/run_ablation.py \
  --data-root "$DATA_ROOT" \
  --output-root "$ABLATION_ROOT" \
  --full-results-root "$FULL_RESULTS_ROOT" \
  --config-json "$CONFIG_JSON" \
  --protocol "$PROTOCOL" \
  --device "$DEVICE" \
  --batch-size "$BATCH_SIZE" \
  --num-workers "$NUM_WORKERS" \
  --epochs "$EPOCHS" \
  --seeds "$PRIORITY_SEEDS" \
  --modes "$PRIORITY_MODES"

echo "[done] priority three-seed ablation table: $ABLATION_ROOT/ablation_table.md"
echo "[done] paired repeated-training reports: $ABLATION_ROOT/paired_vs_full"

"$PYTHON_BIN" tools/retraining_significance.py \
  --full-results-root "$FULL_RESULTS_ROOT" \
  --ablation-root "$ABLATION_ROOT" \
  --output-dir "$ABLATION_ROOT/retraining_statistics" \
  --modes "${PRIORITY_MODES#full }" \
  --seeds "$PRIORITY_SEEDS"

echo "[done] paper-ready repeated-training table: $ABLATION_ROOT/retraining_statistics"
