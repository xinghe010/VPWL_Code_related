#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

: "${DATA_ROOT:?set DATA_ROOT to the data root used by the completed binary run}"
: "${BENCH_ROOT:?set BENCH_ROOT to the E Prover benchmark root}"
: "${EPROVER_BIN:?set EPROVER_BIN to the E Prover executable}"

CHAINY_DIR="${CHAINY_DIR:-${BENCH_ROOT}/dataset/MPTP2078-master/chainy}"
TEST_PROBLEMS="${TEST_PROBLEMS:-${BENCH_ROOT}/dataset/D0/test_problems_provable.json}"
WORK_DIR="${WORK_DIR:-${PROJECT_ROOT}/results_eprover_10round}"
BINARY_RESULTS_ROOT="${BINARY_RESULTS_ROOT:-${PROJECT_ROOT}/results_binary_5seeds}"
CHECKPOINT="${CHECKPOINT:-}"
DEVICE="${DEVICE:-cuda}"
EVAL_WORKERS="${EVAL_WORKERS:-4}"
EVAL_TIME_LIMIT="${EVAL_TIME_LIMIT:-10}"
FEEDBACK_EPOCHS="${FEEDBACK_EPOCHS:-20}"

CHECKPOINT_ARGS=()
if [[ -n "${CHECKPOINT}" ]]; then
  CHECKPOINT_ARGS+=(--checkpoint "${CHECKPOINT}")
else
  CHECKPOINT_ARGS+=(--binary-results-root "${BINARY_RESULTS_ROOT}")
fi

echo "[preflight] current LPWL package + selected binary checkpoint"
python -m eprover_experiment.preflight \
  --data-root "${DATA_ROOT}" \
  --chainy-dir "${CHAINY_DIR}" \
  --test-problems "${TEST_PROBLEMS}" \
  --eprover-bin "${EPROVER_BIN}" \
  "${CHECKPOINT_ARGS[@]}" \
  --device "${DEVICE}" \
  --output-json "${WORK_DIR}/preflight.json"

echo "[run] ten feedback rounds; process remains in the foreground"
python -m eprover_experiment.run_feedback_loop \
  --data-root "${DATA_ROOT}" \
  --chainy-dir "${CHAINY_DIR}" \
  --test-problems "${TEST_PROBLEMS}" \
  --eprover-bin "${EPROVER_BIN}" \
  --work-dir "${WORK_DIR}" \
  "${CHECKPOINT_ARGS[@]}" \
  --rounds 10 \
  --k-values 64 128 256 512 1024 \
  --rank-topk 1024 \
  --eval-time-limit "${EVAL_TIME_LIMIT}" \
  --eval-workers "${EVAL_WORKERS}" \
  --feedback-epochs "${FEEDBACK_EPOCHS}" \
  --device "${DEVICE}" \
  --resume

