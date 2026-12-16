#!/usr/bin/env bash
set -euo pipefail

# One click: (1) Premise Retrieval main experiment, (2) ablation + efficiency.
# The proof-witness layer itself is unchanged; this script only controls data,
# optimization variants, evaluation, resumption, and aggregation.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

BENCHMARK_DIR="${BENCHMARK_DIR:-/path/to/leandojo_benchmark_4}"
WORK_ROOT="${WORK_ROOT:-$PROJECT_ROOT/work}"
RESULTS_ROOT="${RESULTS_ROOT:-$PROJECT_ROOT/results_all}"
PROFILE="${PROFILE:-smoke}"
DEVICE="${DEVICE:-cuda}"
NUM_WORKERS="${NUM_WORKERS:-4}"
BATCH_SIZE="${BATCH_SIZE:-32}"
GROUP_BATCH_SIZE="${GROUP_BATCH_SIZE:-64}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-128}"
GRAPH_CACHE_SIZE="${GRAPH_CACHE_SIZE:-12000}"
CANDIDATE_LIMIT="${CANDIDATE_LIMIT:-256}"
TRAIN_NEGATIVE_LIMIT="${TRAIN_NEGATIVE_LIMIT:-15}"
RANKING_WEIGHT="${RANKING_WEIGHT:-0.2}"
RANKING_MARGIN="${RANKING_MARGIN:-0.2}"
LISTWISE_TEMPERATURE="${LISTWISE_TEMPERATURE:-1.0}"
FUSION_LAMBDAS="${FUSION_LAMBDAS:-0 0.25 0.5 0.75 1.0}"
FORCE_PREPARE="${FORCE_PREPARE:-0}"
FORCE_RETRIEVAL="${FORCE_RETRIEVAL:-0}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"
AMP="${AMP:-1}"

ALL_RANDOM_VARIANTS=(
  graph_only
  explicit_witness
  tensor_r16
  tensor_r32
  tensor_no_relation_gate
  tensor_no_hard_negatives
  tensor_no_listwise
)

case "$PROFILE" in
  smoke)
    SPLITS=(random)
    RANDOM_VARIANTS=(graph_only tensor_r32)
    NOVEL_VARIANTS=()
    MAIN_SEEDS="${MAIN_SEEDS:-42}"
    ABLATION_SEEDS="${ABLATION_SEEDS:-42}"
    EPOCHS="${EPOCHS:-1}"
    PATIENCE="${PATIENCE:-0}"
    MAX_THEOREMS="${MAX_THEOREMS:-50}"
    MAX_STATES_PER_THEOREM="${MAX_STATES_PER_THEOREM:-2}"
    BOOTSTRAP="${BOOTSTRAP:-0}"
    ;;
  paper_fast)
    SPLITS=(random novel_premises)
    RANDOM_VARIANTS=("${ALL_RANDOM_VARIANTS[@]}")
    NOVEL_VARIANTS=(graph_only tensor_r32)
    MAIN_SEEDS="${MAIN_SEEDS:-42}"
    ABLATION_SEEDS="${ABLATION_SEEDS:-42}"
    EPOCHS="${EPOCHS:-3}"
    PATIENCE="${PATIENCE:-2}"
    MAX_THEOREMS="${MAX_THEOREMS:-0}"
    MAX_STATES_PER_THEOREM="${MAX_STATES_PER_THEOREM:-0}"
    BOOTSTRAP="${BOOTSTRAP:-1000}"
    ;;
  paper)
    SPLITS=(random novel_premises)
    RANDOM_VARIANTS=("${ALL_RANDOM_VARIANTS[@]}")
    NOVEL_VARIANTS=(graph_only tensor_r32)
    MAIN_SEEDS="${MAIN_SEEDS:-42 43 44}"
    ABLATION_SEEDS="${ABLATION_SEEDS:-42}"
    EPOCHS="${EPOCHS:-10}"
    PATIENCE="${PATIENCE:-3}"
    MAX_THEOREMS="${MAX_THEOREMS:-0}"
    MAX_STATES_PER_THEOREM="${MAX_STATES_PER_THEOREM:-0}"
    BOOTSTRAP="${BOOTSTRAP:-1000}"
    ;;
  *)
    echo "Unknown PROFILE=$PROFILE (expected smoke, paper_fast, or paper)" >&2
    exit 2
    ;;
esac

RUN_ROOT="$RESULTS_ROOT/premise_retrieval_v2/$PROFILE"
mkdir -p "$WORK_ROOT" "$RUN_ROOT"
if [[ ! -f "$BENCHMARK_DIR/corpus.jsonl" ]]; then
  echo "LeanDojo corpus not found: $BENCHMARK_DIR/corpus.jsonl" >&2
  exit 2
fi

FAILURES_FILE="$RUN_ROOT/failures.log"
MASTER_LOG="$RUN_ROOT/run_all_${PROFILE}.log"
: > "$FAILURES_FILE"
exec > >(tee -a "$MASTER_LOG") 2>&1

echo "[config] profile=$PROFILE benchmark=$BENCHMARK_DIR"
echo "[config] epochs=$EPOCHS patience=$PATIENCE main_seeds=$MAIN_SEEDS ablation_seeds=$ABLATION_SEEDS"
echo "[config] candidates=$CANDIDATE_LIMIT hard_negatives=$TRAIN_NEGATIVE_LIMIT loss=listwise"
echo "[config] workers=$NUM_WORKERS group_batch=$GROUP_BATCH_SIZE eval_batch=$EVAL_BATCH_SIZE cache=$GRAPH_CACHE_SIZE"

AMP_ARGS=()
if [[ "$AMP" == "1" ]]; then
  AMP_ARGS+=(--amp)
fi

record_failure() {
  local name="$1"
  echo "$(date -Is) $name" >> "$FAILURES_FILE"
  echo "[failed] $name" >&2
  if [[ "$CONTINUE_ON_ERROR" != "1" ]]; then
    exit 1
  fi
}

data_root_for_split() {
  local split="$1"
  if [[ "$split" == "random" && -n "${RANDOM_DATA_ROOT:-}" ]]; then
    echo "$RANDOM_DATA_ROOT"
  elif [[ "$split" == "novel_premises" && -n "${NOVEL_DATA_ROOT:-}" ]]; then
    echo "$NOVEL_DATA_ROOT"
  elif [[ "$PROFILE" == "smoke" ]]; then
    echo "$WORK_ROOT/lean_${split}_smoke"
  else
    echo "$WORK_ROOT/lean_${split}_full"
  fi
}

prepare_split() {
  local split="$1"
  local data_root
  data_root="$(data_root_for_split "$split")"
  if [[ "$FORCE_PREPARE" != "1" \
        && -f "$data_root/texts.json" \
        && -f "$data_root/node_dict.pkl" \
        && -f "$data_root/train/raw/train.json" ]]; then
    echo "[prepare] reuse split=$split root=$data_root"
    return 0
  fi
  local max_args=()
  if [[ "$MAX_THEOREMS" != "0" ]]; then
    max_args+=(--max_theorems "$MAX_THEOREMS")
  fi
  if [[ "$MAX_STATES_PER_THEOREM" != "0" ]]; then
    max_args+=(--max_states_per_theorem "$MAX_STATES_PER_THEOREM")
  fi
  if ! python -m lean_witness_v1.prepare_leandojo \
      --benchmark_dir "$BENCHMARK_DIR" \
      --split_name "$split" \
      --output_root "$data_root" \
      --num_negatives 8 \
      --num_in_file_negatives 2 \
      --eval_pool_size "$CANDIDATE_LIMIT" \
      "${max_args[@]}"; then
    record_failure "prepare:$split"
    return 1
  fi
}

prepare_retrieval() {
  local split="$1"
  local data_root force_args=()
  data_root="$(data_root_for_split "$split")"
  if [[ "$FORCE_RETRIEVAL" == "1" ]]; then
    force_args+=(--force)
  fi
  if ! python -m lean_witness_v1.prepare_end_to_end \
      --benchmark_dir "$BENCHMARK_DIR" \
      --split_name "$split" \
      --data_root "$data_root" \
      --methods hybrid \
      --splits train valid test \
      --candidate_limit "$CANDIDATE_LIMIT" \
      --train_negative_limit "$TRAIN_NEGATIVE_LIMIT" \
      "${force_args[@]}"; then
    record_failure "retrieval-prepare:$split"
    return 1
  fi
}

variant_args() {
  local variant="$1"
  VARIANT_ARGS=()
  VARIANT_TRAIN_SPLIT="train_hard_hybrid"
  VARIANT_RANKING_LOSS="listwise"
  case "$variant" in
    graph_only)
      VARIANT_ARGS=(--witness_backend none --no_cross_attn)
      ;;
    explicit_witness)
      VARIANT_ARGS=(--witness_backend explicit --no_cross_attn)
      ;;
    tensor_r16)
      VARIANT_ARGS=(--witness_backend factorized --factor_rank 16)
      ;;
    tensor_r32)
      VARIANT_ARGS=(--witness_backend factorized --factor_rank 32)
      ;;
    tensor_no_relation_gate)
      VARIANT_ARGS=(--witness_backend factorized --factor_rank 32 --no_factor_relation_gate)
      ;;
    tensor_no_hard_negatives)
      VARIANT_ARGS=(--witness_backend factorized --factor_rank 32)
      VARIANT_TRAIN_SPLIT="train"
      ;;
    tensor_no_listwise)
      VARIANT_ARGS=(--witness_backend factorized --factor_rank 32)
      VARIANT_RANKING_LOSS="margin"
      ;;
    *)
      echo "Unknown variant=$variant" >&2
      return 2
      ;;
  esac
}

seeds_for_variant() {
  local variant="$1"
  case "$variant" in
    graph_only|tensor_r32) echo "$MAIN_SEEDS" ;;
    *) echo "$ABLATION_SEEDS" ;;
  esac
}

train_variant() {
  local split="$1" variant="$2" seed="$3"
  local data_root result_dir tag summary
  data_root="$(data_root_for_split "$split")"
  result_dir="$RUN_ROOT/$split/models/$variant/seed_$seed"
  tag="${variant}_s${seed}"
  summary="$result_dir/${tag}_summary.json"
  if [[ -f "$summary" ]]; then
    echo "[train] skip completed split=$split variant=$variant seed=$seed"
    return 0
  fi
  mkdir -p "$result_dir"
  variant_args "$variant"
  echo "[train] split=$split variant=$variant seed=$seed train_split=$VARIANT_TRAIN_SPLIT loss=$VARIANT_RANKING_LOSS"
  if ! python -m lean_witness_v1.main \
      --data_root "$data_root" \
      --train_split "$VARIANT_TRAIN_SPLIT" \
      --valid_split valid_e2e_hybrid \
      --test_split test_e2e_hybrid \
      --results_dir "$result_dir" \
      --epochs "$EPOCHS" \
      --patience "$PATIENCE" \
      --batch_size "$BATCH_SIZE" \
      --group_batch_size "$GROUP_BATCH_SIZE" \
      --eval_batch_size "$EVAL_BATCH_SIZE" \
      --graph_cache_size "$GRAPH_CACHE_SIZE" \
      --num_workers "$NUM_WORKERS" \
      --device "$DEVICE" \
      --seed "$seed" \
      --ranking_weight "$RANKING_WEIGHT" \
      --ranking_margin "$RANKING_MARGIN" \
      --ranking_loss "$VARIANT_RANKING_LOSS" \
      --listwise_temperature "$LISTWISE_TEMPERATURE" \
      --ranking_ks 1 10 32 \
      --bootstrap 0 \
      --test_every 0 \
      --resume \
      --tag "$tag" \
      "${VARIANT_ARGS[@]}" \
      "${AMP_ARGS[@]}"; then
    record_failure "train:$split:$variant:$seed"
    return 1
  fi
}

run_hybrid_baseline() {
  local split="$1" data_root raw metrics
  data_root="$(data_root_for_split "$split")"
  raw="$data_root/test_e2e_hybrid/raw/test_e2e_hybrid.json"
  metrics="$RUN_ROOT/$split/retrieval/hybrid_metrics.json"
  mkdir -p "$(dirname "$metrics")"
  if [[ ! -f "$metrics" ]]; then
    python -m lean_witness_v1.end_to_end_metrics \
      --rankings_json "$raw" \
      --output_json "$metrics" \
      --ranking_ks 1 10 32 \
      --candidate_ks 32 64 128 256 \
      --bootstrap "$BOOTSTRAP" \
      || record_failure "hybrid-baseline:$split"
  fi
}

evaluate_variant() {
  local split="$1" variant="$2" seed="$3"
  local data_root train_dir checkpoint out_dir
  local valid_raw test_raw valid_fused test_fused fusion_meta raw_metrics fused_metrics
  data_root="$(data_root_for_split "$split")"
  train_dir="$RUN_ROOT/$split/models/$variant/seed_$seed"
  checkpoint="$train_dir/${variant}_s${seed}.pt"
  if [[ ! -f "$checkpoint" ]]; then
    record_failure "missing-checkpoint:$split:$variant:$seed"
    return 1
  fi
  out_dir="$RUN_ROOT/$split/retrieval/$variant"
  mkdir -p "$out_dir"
  valid_raw="$out_dir/seed_${seed}_valid_raw_rankings.json"
  test_raw="$out_dir/seed_${seed}_test_raw_rankings.json"
  valid_fused="$out_dir/seed_${seed}_valid_fused_rankings.json"
  test_fused="$out_dir/seed_${seed}_test_fused_rankings.json"
  fusion_meta="$out_dir/seed_${seed}_fusion.json"
  raw_metrics="$out_dir/seed_${seed}_raw_metrics.json"
  fused_metrics="$out_dir/seed_${seed}_fused_metrics.json"
  variant_args "$variant"

  if [[ ! -f "$valid_raw" ]]; then
    python -m lean_witness_v1.export_rankings \
      --data_root "$data_root" --split valid_e2e_hybrid \
      --checkpoint "$checkpoint" --output_json "$valid_raw" \
      --batch_size "$EVAL_BATCH_SIZE" --num_workers "$NUM_WORKERS" \
      --graph_cache_size "$GRAPH_CACHE_SIZE" --device "$DEVICE" \
      "${VARIANT_ARGS[@]}" "${AMP_ARGS[@]}" \
      || record_failure "export-valid:$split:$variant:$seed"
  fi
  if [[ ! -f "$test_raw" ]]; then
    python -m lean_witness_v1.export_rankings \
      --data_root "$data_root" --split test_e2e_hybrid \
      --checkpoint "$checkpoint" --output_json "$test_raw" \
      --batch_size "$EVAL_BATCH_SIZE" --num_workers "$NUM_WORKERS" \
      --graph_cache_size "$GRAPH_CACHE_SIZE" --device "$DEVICE" \
      "${VARIANT_ARGS[@]}" "${AMP_ARGS[@]}" \
      || record_failure "export-test:$split:$variant:$seed"
  fi
  if [[ ! -f "$test_fused" || ! -f "$fusion_meta" ]]; then
    python -m lean_witness_v1.tune_score_fusion \
      --valid_rankings "$valid_raw" --test_rankings "$test_raw" \
      --output_valid "$valid_fused" --output_test "$test_fused" \
      --output_metadata "$fusion_meta" \
      --lambdas $FUSION_LAMBDAS \
      --ranking_ks 1 10 32 --candidate_ks 32 64 128 256 \
      || record_failure "fusion:$split:$variant:$seed"
  fi
  if [[ ! -f "$raw_metrics" ]]; then
    python -m lean_witness_v1.end_to_end_metrics \
      --rankings_json "$test_raw" --output_json "$raw_metrics" \
      --ranking_ks 1 10 32 --candidate_ks 32 64 128 256 \
      --bootstrap "$BOOTSTRAP" --seed "$seed" \
      || record_failure "raw-metrics:$split:$variant:$seed"
  fi
  if [[ ! -f "$fused_metrics" ]]; then
    python -m lean_witness_v1.end_to_end_metrics \
      --rankings_json "$test_fused" --output_json "$fused_metrics" \
      --ranking_ks 1 10 32 --candidate_ks 32 64 128 256 \
      --bootstrap "$BOOTSTRAP" --seed "$seed" \
      || record_failure "fused-metrics:$split:$variant:$seed"
  fi
}

for split in "${SPLITS[@]}"; do
  if ! prepare_split "$split"; then
    continue
  fi
  if ! prepare_retrieval "$split"; then
    continue
  fi
  run_hybrid_baseline "$split"
  if [[ "$split" == "random" ]]; then
    variants=("${RANDOM_VARIANTS[@]}")
  else
    variants=("${NOVEL_VARIANTS[@]}")
  fi
  for variant in "${variants[@]}"; do
    for seed in $(seeds_for_variant "$variant"); do
      if train_variant "$split" "$variant" "$seed"; then
        evaluate_variant "$split" "$variant" "$seed"
      fi
    done
  done
done

python -m lean_witness_v1.aggregate_experiments \
  --results_root "$RUN_ROOT" \
  --output_dir "$RUN_ROOT/tables" \
  || record_failure "aggregate"

if [[ -s "$FAILURES_FILE" ]]; then
  echo "[done-with-failures] see $FAILURES_FILE"
  exit 1
fi
echo "[done] main_table=$RUN_ROOT/tables/premise_retrieval_results.md"
echo "[done] ablation_table=$RUN_ROOT/tables/ablation_efficiency_results.md"
