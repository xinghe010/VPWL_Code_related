#!/usr/bin/env bash
set -euo pipefail

BENCHMARK_DIR="${BENCHMARK_DIR:-/path/to/leandojo_benchmark_4}"
SPLIT_NAME="${SPLIT_NAME:-random}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./work/lean_random_prepared}"
RESULTS_DIR="${RESULTS_DIR:-./results/lean_random_full}"
NUM_NEGATIVES="${NUM_NEGATIVES:-8}"
NUM_IN_FILE_NEGATIVES="${NUM_IN_FILE_NEGATIVES:-2}"
EVAL_POOL_SIZE="${EVAL_POOL_SIZE:-256}"
EPOCHS="${EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-32}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-256}"
WITNESS_BACKEND="${WITNESS_BACKEND:-factorized}"
FACTOR_RANK="${FACTOR_RANK:-32}"
NUM_WORKERS="${NUM_WORKERS:-4}"
TEST_EVERY="${TEST_EVERY:-0}"
AMP="${AMP:-1}"
RANKING_WEIGHT="${RANKING_WEIGHT:-0.2}"
RANKING_MARGIN="${RANKING_MARGIN:-0.2}"
TAG="${TAG:-lean_witness_v1}"
FORCE_PREPARE="${FORCE_PREPARE:-0}"

export PYTHONPATH="${PYTHONPATH:-$(pwd)}"

AMP_ARGS=()
if [[ "$AMP" == "1" ]]; then
  AMP_ARGS+=(--amp)
fi

if [[ "$FORCE_PREPARE" == "1" || ! -f "$OUTPUT_ROOT/texts.json" || ! -f "$OUTPUT_ROOT/node_dict.pkl" ]]; then
  python -m lean_witness_v1.prepare_leandojo \
    --benchmark_dir "$BENCHMARK_DIR" \
    --split_name "$SPLIT_NAME" \
    --output_root "$OUTPUT_ROOT" \
    --num_negatives "$NUM_NEGATIVES" \
    --num_in_file_negatives "$NUM_IN_FILE_NEGATIVES" \
    --eval_pool_size "$EVAL_POOL_SIZE"
else
  echo "[prepare] reuse $OUTPUT_ROOT (set FORCE_PREPARE=1 to rebuild)"
fi

python -m lean_witness_v1.main \
  --data_root "$OUTPUT_ROOT" \
  --results_dir "$RESULTS_DIR" \
  --epochs "$EPOCHS" \
  --batch_size "$BATCH_SIZE" \
  --eval_batch_size "$EVAL_BATCH_SIZE" \
  --witness_backend "$WITNESS_BACKEND" \
  --factor_rank "$FACTOR_RANK" \
  --num_workers "$NUM_WORKERS" \
  --test_every "$TEST_EVERY" \
  --ranking_weight "$RANKING_WEIGHT" \
  --ranking_margin "$RANKING_MARGIN" \
  --tag "$TAG" \
  "${AMP_ARGS[@]}"

python -m lean_witness_v1.export_rankings \
  --data_root "$OUTPUT_ROOT" \
  --split test \
  --checkpoint "$RESULTS_DIR/$TAG.pt" \
  --witness_backend "$WITNESS_BACKEND" \
  --factor_rank "$FACTOR_RANK" \
  --num_workers "$NUM_WORKERS" \
  --batch_size "$EVAL_BATCH_SIZE" \
  --output_json "$RESULTS_DIR/test_rankings.json" \
  "${AMP_ARGS[@]}"

python -m lean_witness_v1.metrics_rankings \
  --rankings_json "$RESULTS_DIR/test_rankings.json" \
  --output_json "$RESULTS_DIR/test_ranking_metrics.json" \
  --ks 1 10 32
