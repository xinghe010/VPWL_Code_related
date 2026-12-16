#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

: "${DATA_ROOT:?set DATA_ROOT to the completed MPTP2078 binary data root}"
: "${BENCH_ROOT:?set BENCH_ROOT to the E Prover benchmark root}"
: "${EPROVER_BIN:?set EPROVER_BIN to the E Prover executable}"

CHAINY_DIR="${CHAINY_DIR:-${BENCH_ROOT}/dataset/MPTP2078-master/chainy}"
TEST_PROBLEMS="${TEST_PROBLEMS:-${BENCH_ROOT}/dataset/D0/test_problems_provable.json}"
BINARY_RESULTS_ROOT="${BINARY_RESULTS_ROOT:-${PROJECT_ROOT}/results_binary_5seeds}"
CHECKPOINT="${CHECKPOINT:-${BINARY_RESULTS_ROOT}/seed_42/best_validation_acc.pt}"
BOOTSTRAP_FEEDBACK_JSON="${BOOTSTRAP_FEEDBACK_JSON:-${PROJECT_ROOT}/eprover_experiment/protocol_assets/formula_exact_join_seed42_round1_feedback.json}"
TUNING_ROOT="${TUNING_ROOT:-${PROJECT_ROOT}/results_eprover_feedback_tuning}"
TUNING_GRID="${TUNING_GRID:-${PROJECT_ROOT}/eprover_experiment/protocol_assets/eprover_tuning_grid.json}"
TUNE_EPOCHS="${TUNE_EPOCHS:-40}"
TUNE_SEEDS="${TUNE_SEEDS:-42 123}"
TUNE_BATCH_SIZE="${TUNE_BATCH_SIZE:-32}"
DEVICE="${DEVICE:-cuda}"
NUM_WORKERS="${NUM_WORKERS:-0}"

if [[ ! -f "$CHECKPOINT" ]]; then
  echo "checkpoint not found: $CHECKPOINT" >&2
  exit 2
fi
if [[ ! -f "$BOOTSTRAP_FEEDBACK_JSON" ]]; then
  echo "bootstrap feedback not found: $BOOTSTRAP_FEEDBACK_JSON" >&2
  exit 2
fi

python -m eprover_experiment.tune_feedback \
  --checkpoint "$CHECKPOINT" \
  --data-root "$DATA_ROOT" \
  --chainy-dir "$CHAINY_DIR" \
  --test-problems "$TEST_PROBLEMS" \
  --bootstrap-feedback-json "$BOOTSTRAP_FEEDBACK_JSON" \
  --output-root "$TUNING_ROOT" \
  --grid "$TUNING_GRID" \
  --device "$DEVICE" \
  --num-workers "$NUM_WORKERS" \
  --batch-size "$TUNE_BATCH_SIZE" \
  --epochs "$TUNE_EPOCHS" \
  --seeds "$TUNE_SEEDS"

# shellcheck disable=SC1090
source "$TUNING_ROOT/best_eprover_config.env"
export WORK_DIR="${WORK_DIR:-${PROJECT_ROOT}/results_eprover_tuned_cascade_seed42}"
export ROUND_SEED="${ROUND_SEED:-42}"
export USE_LEGACY_BOOTSTRAP="${USE_LEGACY_BOOTSTRAP:-1}"
export ROUND1_INIT="${ROUND1_INIT:-scratch}"
export EVAL_WORKERS="${EVAL_WORKERS:-1}"

bash eprover_experiment/run_original_protocol_10rounds.sh

echo "[done] tuned E Prover outputs: $WORK_DIR/summary"
