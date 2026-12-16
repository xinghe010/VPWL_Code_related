#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

: "${DATA_ROOT:?set DATA_ROOT to the completed MPTP2078 binary data root}"
: "${BENCH_ROOT:?set BENCH_ROOT to the E Prover benchmark root}"
: "${EPROVER_BIN:?set EPROVER_BIN to the E Prover executable}"

CHAINY_DIR="${CHAINY_DIR:-${BENCH_ROOT}/dataset/MPTP2078-master/chainy}"
TEST_PROBLEMS="${TEST_PROBLEMS:-${BENCH_ROOT}/dataset/D0/test_problems_provable.json}"
BINARY_RESULTS_ROOT="${BINARY_RESULTS_ROOT:-${PROJECT_ROOT}/results_binary_5seeds}"
CHECKPOINT="${CHECKPOINT:-${BINARY_RESULTS_ROOT}/seed_42/best_validation_acc.pt}"
WORK_DIR="${WORK_DIR:-${PROJECT_ROOT}/results_eprover_original_cascade_seed42}"
DEVICE="${DEVICE:-cuda}"
EVAL_WORKERS="${EVAL_WORKERS:-1}"
EVAL_TIME_LIMIT="${EVAL_TIME_LIMIT:-10}"
USE_LEGACY_BOOTSTRAP="${USE_LEGACY_BOOTSTRAP:-1}"
ROUND1_INIT="${ROUND1_INIT:-scratch}"
ROUND1_EPOCHS="${ROUND1_EPOCHS:-100}"
LATER_ROUND_EPOCHS="${LATER_ROUND_EPOCHS:-20}"
NUM_WORKERS="${NUM_WORKERS:-0}"
FEEDBACK_BATCH_SIZE="${FEEDBACK_BATCH_SIZE:-32}"
FEEDBACK_LR="${FEEDBACK_LR:-0.001}"
FEEDBACK_WEIGHT_DECAY="${FEEDBACK_WEIGHT_DECAY:-0.0001}"
FEEDBACK_LR_STEP="${FEEDBACK_LR_STEP:-50}"
FEEDBACK_LR_GAMMA="${FEEDBACK_LR_GAMMA:-0.5}"
RANKING_WEIGHT="${RANKING_WEIGHT:-0.2}"
RANKING_MARGIN="${RANKING_MARGIN:-0.2}"
PROOF_POSITIVE_WEIGHT="${PROOF_POSITIVE_WEIGHT:-2.0}"
HARD_NEGATIVE_RATIO="${HARD_NEGATIVE_RATIO:-1.0}"
HARD_NEGATIVE_TOPN="${HARD_NEGATIVE_TOPN:-128}"
ROUND_SEED="${ROUND_SEED:-42}"

if [[ ! -f "${CHECKPOINT}" ]]; then
  echo "seed-42 checkpoint not found: ${CHECKPOINT}" >&2
  echo "Set CHECKPOINT explicitly or finish the five-seed binary run first." >&2
  exit 2
fi

BOOTSTRAP_ARGS=()
if [[ "${USE_LEGACY_BOOTSTRAP}" == "1" ]]; then
  BOOTSTRAP_FEEDBACK_JSON="${BOOTSTRAP_FEEDBACK_JSON:-${PROJECT_ROOT}/eprover_experiment/protocol_assets/formula_exact_join_seed42_round1_feedback.json}"
  if [[ ! -f "${BOOTSTRAP_FEEDBACK_JSON}" ]]; then
    echo "legacy bootstrap feedback not found: ${BOOTSTRAP_FEEDBACK_JSON}" >&2
    exit 2
  fi
  BOOTSTRAP_ARGS+=(--bootstrap-feedback-json "${BOOTSTRAP_FEEDBACK_JSON}")
else
  echo "[protocol] no external bootstrap; Round 0 proofs will initialize feedback"
fi

echo "[preflight] frozen LPWL core + seed-42 checkpoint"
python -m eprover_experiment.preflight \
  --data-root "${DATA_ROOT}" \
  --chainy-dir "${CHAINY_DIR}" \
  --test-problems "${TEST_PROBLEMS}" \
  --eprover-bin "${EPROVER_BIN}" \
  --checkpoint "${CHECKPOINT}" \
  --device "${DEVICE}" \
  --output-json "${WORK_DIR}/preflight.json"

echo "[run] historical cascade + weighted CE + pairwise ranking loss"
python -m eprover_experiment.run_original_protocol \
  --data-root "${DATA_ROOT}" \
  --chainy-dir "${CHAINY_DIR}" \
  --test-problems "${TEST_PROBLEMS}" \
  --eprover-bin "${EPROVER_BIN}" \
  --work-dir "${WORK_DIR}" \
  --checkpoint "${CHECKPOINT}" \
  "${BOOTSTRAP_ARGS[@]}" \
  --rounds 10 \
  --k-values 32 64 128 256 512 1024 \
  --rank-topk 1024 \
  --eval-time-limit "${EVAL_TIME_LIMIT}" \
  --eval-workers "${EVAL_WORKERS}" \
  --round1-init "${ROUND1_INIT}" \
  --round1-epochs "${ROUND1_EPOCHS}" \
  --later-round-epochs "${LATER_ROUND_EPOCHS}" \
  --feedback-batch-size "${FEEDBACK_BATCH_SIZE}" \
  --feedback-lr "${FEEDBACK_LR}" \
  --feedback-weight-decay "${FEEDBACK_WEIGHT_DECAY}" \
  --feedback-lr-step "${FEEDBACK_LR_STEP}" \
  --feedback-lr-gamma "${FEEDBACK_LR_GAMMA}" \
  --ranking-weight "${RANKING_WEIGHT}" \
  --ranking-margin "${RANKING_MARGIN}" \
  --proof-positive-weight "${PROOF_POSITIVE_WEIGHT}" \
  --hard-negative-ratio "${HARD_NEGATIVE_RATIO}" \
  --hard-negative-topn "${HARD_NEGATIVE_TOPN}" \
  --seed "${ROUND_SEED}" \
  --device "${DEVICE}" \
  --num-workers "${NUM_WORKERS}" \
  --resume
