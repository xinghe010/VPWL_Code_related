#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_ROOT="${DATA_ROOT:?Set DATA_ROOT to the frozen MPTP2078 dataset directory}"
ABLATION_ROOT="${ABLATION_ROOT:-$PROJECT_ROOT/results_binary_ablation_deadline_seed42}"
FULL_RESULTS_ROOT="${FULL_RESULTS_ROOT:-$PROJECT_ROOT/results_binary_5seeds}"
OUTPUT_DIR="${OUTPUT_DIR:-$ABLATION_ROOT/statistics_seed42}"
SIGNIFICANCE_SEED="${SIGNIFICANCE_SEED:-42}"
BOOTSTRAP_SAMPLES="${BOOTSTRAP_SAMPLES:-10000}"
PERMUTATION_SAMPLES="${PERMUTATION_SAMPLES:-20000}"
ABLATION_MODES="${ABLATION_MODES:-no_cross_attention no_edge_type no_structured_alignment no_literal_pool proof_witness_only similarity_only}"
ALLOW_MISSING="${ALLOW_MISSING:-0}"
RETRAINING_MODES="${RETRAINING_MODES:-similarity_only}"
RETRAINING_SEEDS="${RETRAINING_SEEDS:-0 1 42}"

ARGS=(
  --ablation-root "$ABLATION_ROOT"
  --full-results-root "$FULL_RESULTS_ROOT"
  --data-root "$DATA_ROOT"
  --output-dir "$OUTPUT_DIR"
  --seed "$SIGNIFICANCE_SEED"
  --modes "$ABLATION_MODES"
  --bootstrap-samples "$BOOTSTRAP_SAMPLES"
  --permutation-samples "$PERMUTATION_SAMPLES"
)
if [[ "$ALLOW_MISSING" == "1" ]]; then
  ARGS+=(--allow-missing)
fi

"$PYTHON_BIN" tools/ablation_significance.py "${ARGS[@]}"

echo "[done] paper-ready statistics: $OUTPUT_DIR"
echo "       - ablation_significance.md"
echo "       - ablation_significance.tex"
echo "       - ablation_significance.csv"
echo "       - ablation_significance.json"

RETRAINING_READY=1
for MODE in $RETRAINING_MODES; do
  for SEED in $RETRAINING_SEEDS; do
    if [[ ! -f "$ABLATION_ROOT/$MODE/seed_$SEED/summary.json" ]]; then
      RETRAINING_READY=0
    fi
  done
done

if [[ "$RETRAINING_READY" == "1" ]]; then
  "$PYTHON_BIN" tools/retraining_significance.py \
    --full-results-root "$FULL_RESULTS_ROOT" \
    --ablation-root "$ABLATION_ROOT" \
    --output-dir "$ABLATION_ROOT/retraining_statistics" \
    --modes "$RETRAINING_MODES" \
    --seeds "$RETRAINING_SEEDS"
  echo "[done] repeated-training statistics: $ABLATION_ROOT/retraining_statistics"
else
  echo "[pending] repeated-training statistics need all requested mode/seed runs."
fi
