#!/usr/bin/env bash
set -euo pipefail

# Anonymous partial reproduction entry point for the LeanDojo experiment.
# It requires prepared base graph data and never builds or redistributes the
# raw benchmark-to-graph dataset.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

: "${BENCHMARK_DIR:?Set BENCHMARK_DIR to the official LeanDojo Benchmark 4 directory}"
: "${RANDOM_DATA_ROOT:?Set RANDOM_DATA_ROOT to the prepared random-split root}"
: "${NOVEL_DATA_ROOT:?Set NOVEL_DATA_ROOT to the prepared novel-premises root}"

RESULTS_ROOT="${RESULTS_ROOT:-$PROJECT_ROOT/artifact_results}"
RUN_ROOT="$RESULTS_ROOT/lean_retrieval"
DEVICE="${DEVICE:-cuda}"
MAIN_SEEDS="${MAIN_SEEDS:-42}"
ABLATION_SEEDS="${ABLATION_SEEDS:-42}"
EPOCHS="${EPOCHS:-3}"
PATIENCE="${PATIENCE:-2}"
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
AMP="${AMP:-1}"
RUN_ABLATIONS="${RUN_ABLATIONS:-1}"

mkdir -p "$RUN_ROOT"

check_benchmark() {
  local split="$1"
  local name
  [[ -f "$BENCHMARK_DIR/corpus.jsonl" ]] || {
    echo "Missing $BENCHMARK_DIR/corpus.jsonl" >&2; exit 2;
  }
  for name in train val test; do
    [[ -f "$BENCHMARK_DIR/$split/$name.json" ]] || {
      echo "Missing $BENCHMARK_DIR/$split/$name.json" >&2; exit 2;
    }
  done
}

check_prepared_root() {
  local root="$1"
  local split
  [[ -f "$root/texts.json" ]] || { echo "Missing $root/texts.json" >&2; exit 2; }
  [[ -f "$root/node_dict.pkl" ]] || { echo "Missing $root/node_dict.pkl" >&2; exit 2; }
  for split in train valid test; do
    [[ -f "$root/$split/raw/$split.json" ]] || {
      echo "Missing $root/$split/raw/$split.json" >&2; exit 2;
    }
  done
}

check_benchmark random
check_benchmark novel_premises
check_prepared_root "$RANDOM_DATA_ROOT"
check_prepared_root "$NOVEL_DATA_ROOT"

AMP_ARGS=()
if [[ "$AMP" == "1" ]]; then AMP_ARGS+=(--amp); fi

data_root_for_split() {
  if [[ "$1" == "random" ]]; then echo "$RANDOM_DATA_ROOT"; else echo "$NOVEL_DATA_ROOT"; fi
}

variant_args() {
  VARIANT_ARGS=()
  VARIANT_TRAIN_SPLIT="train_hard_hybrid"
  VARIANT_RANKING_LOSS="listwise"
  case "$1" in
    graph_only) VARIANT_ARGS=(--witness_backend none --no_cross_attn) ;;
    explicit_witness) VARIANT_ARGS=(--witness_backend explicit --no_cross_attn) ;;
    tensor_r16) VARIANT_ARGS=(--witness_backend factorized --factor_rank 16) ;;
    tensor_r32) VARIANT_ARGS=(--witness_backend factorized --factor_rank 32) ;;
    tensor_no_relation_gate)
      VARIANT_ARGS=(--witness_backend factorized --factor_rank 32 --no_factor_relation_gate) ;;
    tensor_no_hard_negatives)
      VARIANT_ARGS=(--witness_backend factorized --factor_rank 32)
      VARIANT_TRAIN_SPLIT="train" ;;
    tensor_no_listwise)
      VARIANT_ARGS=(--witness_backend factorized --factor_rank 32)
      VARIANT_RANKING_LOSS="margin" ;;
    *) echo "Unknown variant: $1" >&2; exit 2 ;;
  esac
}

prepare_candidates() {
  local split="$1" root
  root="$(data_root_for_split "$split")"
  python -m lean_witness_v1.prepare_end_to_end \
    --benchmark_dir "$BENCHMARK_DIR" \
    --split_name "$split" \
    --data_root "$root" \
    --methods hybrid \
    --splits train valid test \
    --candidate_limit "$CANDIDATE_LIMIT" \
    --train_negative_limit "$TRAIN_NEGATIVE_LIMIT"
}

run_hybrid_metrics() {
  local split="$1" root output
  root="$(data_root_for_split "$split")"
  output="$RUN_ROOT/$split/retrieval/hybrid_metrics.json"
  mkdir -p "$(dirname "$output")"
  python -m lean_witness_v1.end_to_end_metrics \
    --rankings_json "$root/test_e2e_hybrid/raw/test_e2e_hybrid.json" \
    --output_json "$output" \
    --ranking_ks 1 10 32 \
    --candidate_ks 32 64 128 256 \
    --bootstrap 1000
}

train_and_evaluate() {
  local split="$1" variant="$2" seed="$3"
  local root model_dir tag checkpoint retrieval_dir
  local valid_raw test_raw valid_fused test_fused fusion
  root="$(data_root_for_split "$split")"
  variant_args "$variant"
  model_dir="$RUN_ROOT/$split/models/$variant/seed_$seed"
  tag="${variant}_s${seed}"
  checkpoint="$model_dir/$tag.pt"
  mkdir -p "$model_dir"

  if [[ ! -f "$model_dir/${tag}_summary.json" ]]; then
    python -m lean_witness_v1.main \
      --data_root "$root" \
      --train_split "$VARIANT_TRAIN_SPLIT" \
      --valid_split valid_e2e_hybrid \
      --test_split test_e2e_hybrid \
      --results_dir "$model_dir" \
      --epochs "$EPOCHS" --patience "$PATIENCE" \
      --batch_size "$BATCH_SIZE" \
      --group_batch_size "$GROUP_BATCH_SIZE" \
      --eval_batch_size "$EVAL_BATCH_SIZE" \
      --graph_cache_size "$GRAPH_CACHE_SIZE" \
      --num_workers "$NUM_WORKERS" \
      --device "$DEVICE" --seed "$seed" \
      --ranking_weight "$RANKING_WEIGHT" \
      --ranking_margin "$RANKING_MARGIN" \
      --ranking_loss "$VARIANT_RANKING_LOSS" \
      --listwise_temperature "$LISTWISE_TEMPERATURE" \
      --ranking_ks 1 10 32 --bootstrap 0 --test_every 0 \
      --resume --tag "$tag" \
      "${VARIANT_ARGS[@]}" "${AMP_ARGS[@]}"
  fi

  [[ -f "$checkpoint" ]] || { echo "Missing checkpoint $checkpoint" >&2; exit 1; }
  retrieval_dir="$RUN_ROOT/$split/retrieval/$variant"
  mkdir -p "$retrieval_dir"
  valid_raw="$retrieval_dir/seed_${seed}_valid_raw_rankings.json"
  test_raw="$retrieval_dir/seed_${seed}_test_raw_rankings.json"
  valid_fused="$retrieval_dir/seed_${seed}_valid_fused_rankings.json"
  test_fused="$retrieval_dir/seed_${seed}_test_fused_rankings.json"
  fusion="$retrieval_dir/seed_${seed}_fusion.json"

  python -m lean_witness_v1.export_rankings \
    --data_root "$root" --split valid_e2e_hybrid \
    --checkpoint "$checkpoint" --output_json "$valid_raw" \
    --batch_size "$EVAL_BATCH_SIZE" --num_workers "$NUM_WORKERS" \
    --graph_cache_size "$GRAPH_CACHE_SIZE" --device "$DEVICE" \
    "${VARIANT_ARGS[@]}" "${AMP_ARGS[@]}"
  python -m lean_witness_v1.export_rankings \
    --data_root "$root" --split test_e2e_hybrid \
    --checkpoint "$checkpoint" --output_json "$test_raw" \
    --batch_size "$EVAL_BATCH_SIZE" --num_workers "$NUM_WORKERS" \
    --graph_cache_size "$GRAPH_CACHE_SIZE" --device "$DEVICE" \
    "${VARIANT_ARGS[@]}" "${AMP_ARGS[@]}"
  python -m lean_witness_v1.tune_score_fusion \
    --valid_rankings "$valid_raw" --test_rankings "$test_raw" \
    --output_valid "$valid_fused" --output_test "$test_fused" \
    --output_metadata "$fusion" --lambdas $FUSION_LAMBDAS \
    --ranking_ks 1 10 32 --candidate_ks 32 64 128 256
  python -m lean_witness_v1.end_to_end_metrics \
    --rankings_json "$test_raw" \
    --output_json "$retrieval_dir/seed_${seed}_raw_metrics.json" \
    --ranking_ks 1 10 32 --candidate_ks 32 64 128 256 \
    --bootstrap 1000 --seed "$seed"
  python -m lean_witness_v1.end_to_end_metrics \
    --rankings_json "$test_fused" \
    --output_json "$retrieval_dir/seed_${seed}_fused_metrics.json" \
    --ranking_ks 1 10 32 --candidate_ks 32 64 128 256 \
    --bootstrap 1000 --seed "$seed"
}

for split in random novel_premises; do
  prepare_candidates "$split"
  run_hybrid_metrics "$split"
  for variant in graph_only tensor_r32; do
    for seed in $MAIN_SEEDS; do train_and_evaluate "$split" "$variant" "$seed"; done
  done
done

if [[ "$RUN_ABLATIONS" == "1" ]]; then
  for variant in explicit_witness tensor_r16 tensor_no_relation_gate tensor_no_hard_negatives tensor_no_listwise; do
    for seed in $ABLATION_SEEDS; do train_and_evaluate random "$variant" "$seed"; done
  done
fi

python -m lean_witness_v1.aggregate_experiments \
  --results_root "$RUN_ROOT" \
  --output_dir "$RUN_ROOT/tables"

echo "[done] $RUN_ROOT/tables/AAAI_TABLES.md"

