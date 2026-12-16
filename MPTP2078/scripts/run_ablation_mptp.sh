#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_ROOT="${DATA_ROOT:?Set DATA_ROOT to the MPTP2078 dataset directory}"
DEVICE="${DEVICE:-cuda}"
PROTOCOL="${PROTOCOL:-legacy_v72}"
PROVENANCE_MANIFEST="${PROVENANCE_MANIFEST:-}"
TUNING_ROOT="${TUNING_ROOT:-$PROJECT_ROOT/results_binary_tuning}"
CONFIG_JSON="${CONFIG_JSON:-$TUNING_ROOT/best_config.json}"
ABLATION_ROOT="${ABLATION_ROOT:-$PROJECT_ROOT/results_binary_ablation_tuned}"
FULL_RESULTS_ROOT="${FULL_RESULTS_ROOT:-$PROJECT_ROOT/results_binary_tuned_5seeds}"
ABLATION_SEEDS="${ABLATION_SEEDS:-0 1 42}"
ABLATION_EPOCHS="${ABLATION_EPOCHS:-200}"
ABLATION_MODES="${ABLATION_MODES:-full no_cross_attention no_edge_type no_structured_alignment no_literal_pool proof_witness_only similarity_only}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-0}"

ARGS=(
  --data-root "$DATA_ROOT"
  --output-root "$ABLATION_ROOT"
  --full-results-root "$FULL_RESULTS_ROOT"
  --config-json "$CONFIG_JSON"
  --protocol "$PROTOCOL"
  --device "$DEVICE"
  --batch-size "$BATCH_SIZE"
  --num-workers "$NUM_WORKERS"
  --epochs "$ABLATION_EPOCHS"
  --seeds "$ABLATION_SEEDS"
  --modes "$ABLATION_MODES"
)
if [[ -n "$PROVENANCE_MANIFEST" ]]; then
  ARGS+=(--provenance-manifest "$PROVENANCE_MANIFEST")
fi
"$PYTHON_BIN" tools/run_ablation.py "${ARGS[@]}"
