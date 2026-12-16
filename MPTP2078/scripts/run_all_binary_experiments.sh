#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# First select hyperparameters using validation only, then run the formal
# five-seed test, and finally run MPTP-only component ablations.
bash scripts/run_tuning_and_final_5seeds.sh
bash scripts/run_ablation_mptp.sh

BASELINE_RESULTS="${BASELINE_RESULTS:-$PROJECT_ROOT/results_binary_5seeds}"
OURS_RESULTS="${OURS_RESULTS:-$PROJECT_ROOT/results_binary_tuned_5seeds}"
if [[ -f "$BASELINE_RESULTS/seed_0/test_predictions.json" ]]; then
  export BASELINE_RESULTS OURS_RESULTS
  bash scripts/run_binary_significance.sh
else
  echo "[warning] default five-seed predictions not found; skipping tuned-vs-default significance"
fi

echo "[done] binary tuning, five-seed test, ablations, and available paired tests are complete"
