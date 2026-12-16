#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

PYTHON_BIN="${PYTHON_BIN:-python}"
BASELINE_RESULTS="${BASELINE_RESULTS:-$PROJECT_ROOT/results_binary_5seeds}"
OURS_RESULTS="${OURS_RESULTS:-$PROJECT_ROOT/results_binary_tuned_5seeds}"
SIGNIFICANCE_OUTPUT="${SIGNIFICANCE_OUTPUT:-$OURS_RESULTS/aggregate/significance_vs_default.json}"
SIGNIFICANCE_SEEDS="${SIGNIFICANCE_SEEDS:-0 1 42 123 2025}"
BOOTSTRAP_SAMPLES="${BOOTSTRAP_SAMPLES:-10000}"
PERMUTATION_SAMPLES="${PERMUTATION_SAMPLES:-10000}"
SIGNIFICANCE_ALPHA="${SIGNIFICANCE_ALPHA:-0.05}"

"$PYTHON_BIN" tools/paired_significance.py \
  --ours-results "$OURS_RESULTS" \
  --baseline-results "$BASELINE_RESULTS" \
  --output "$SIGNIFICANCE_OUTPUT" \
  --ours-name "LPWL tuned" \
  --baseline-name "LPWL default" \
  --seeds "$SIGNIFICANCE_SEEDS" \
  --bootstrap-samples "$BOOTSTRAP_SAMPLES" \
  --permutation-samples "$PERMUTATION_SAMPLES" \
  --alpha "$SIGNIFICANCE_ALPHA"

echo "[done] paired significance: $SIGNIFICANCE_OUTPUT"
