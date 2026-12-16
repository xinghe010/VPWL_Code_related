#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_ROOT="${DATA_ROOT:-/home/icdc/dataset_why/dataset}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/results_join_tensor_seed42}"
CACHE_DIR="${CACHE_DIR:-$PROJECT_ROOT/join_tensor_cache}"
DEVICE="${DEVICE:-cuda}"
PROTOCOL="${PROTOCOL:-legacy_v72}"
PROVENANCE_MANIFEST="${PROVENANCE_MANIFEST:-}"
EPOCHS="${EPOCHS:-200}"
BATCH_SIZE="${BATCH_SIZE:-32}"
HIDDEN="${HIDDEN:-256}"
LAYERS="${LAYERS:-3}"
LR="${LR:-0.001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0001}"
LR_STEP="${LR_STEP:-50}"
LR_GAMMA="${LR_GAMMA:-0.5}"
DROPOUT="${DROPOUT:-0.1}"
TYPE_DIM="${TYPE_DIM:-16}"
N_RULES="${N_RULES:-8}"
SEED="${SEED:-42}"
NUM_WORKERS="${NUM_WORKERS:-0}"
PROFILE_BATCHES="${PROFILE_BATCHES:-30}"
PROFILE_WARMUP_BATCHES="${PROFILE_WARMUP_BATCHES:-3}"
PROFILE_REPEATS="${PROFILE_REPEATS:-2}"
CERTIFICATE_BATCHES="${CERTIFICATE_BATCHES:-3}"
CERTIFICATE_BATCH_SIZE="${CERTIFICATE_BATCH_SIZE:-4}"
CERTIFICATE_DEVICE="${CERTIFICATE_DEVICE:-cpu}"
TOLERANCE="${TOLERANCE:-1e-5}"
LEGACY_CHECKPOINT="${LEGACY_CHECKPOINT:-}"
RUN_TESTS="${RUN_TESTS:-1}"

if [[ ! -f "$DATA_ROOT/statements" || ! -f "$DATA_ROOT/node_dict.pkl" ]]; then
  echo "MPTP2078 data not found at DATA_ROOT=$DATA_ROOT" >&2
  echo "Set DATA_ROOT to the directory containing statements and node_dict.pkl." >&2
  exit 2
fi

mkdir -p "$OUTPUT_DIR" "$CACHE_DIR"

"$PYTHON_BIN" tools/preflight.py --device "$DEVICE"
if [[ "$RUN_TESTS" == "1" ]]; then
  "$PYTHON_BIN" -m unittest \
    join_tensor_ablation.tests.test_exact_join -v
fi

ARGS=(
  --data_root "$DATA_ROOT"
  --output_dir "$OUTPUT_DIR"
  --cache_dir "$CACHE_DIR"
  --protocol "$PROTOCOL"
  --epochs "$EPOCHS"
  --batch_size "$BATCH_SIZE"
  --hidden "$HIDDEN"
  --layers "$LAYERS"
  --lr "$LR"
  --weight_decay "$WEIGHT_DECAY"
  --lr_step "$LR_STEP"
  --lr_gamma "$LR_GAMMA"
  --dropout "$DROPOUT"
  --type_dim "$TYPE_DIM"
  --n_rules "$N_RULES"
  --seed "$SEED"
  --device "$DEVICE"
  --num_workers "$NUM_WORKERS"
  --profile_batches "$PROFILE_BATCHES"
  --profile_warmup_batches "$PROFILE_WARMUP_BATCHES"
  --profile_repeats "$PROFILE_REPEATS"
  --certificate_batches "$CERTIFICATE_BATCHES"
  --certificate_batch_size "$CERTIFICATE_BATCH_SIZE"
  --certificate_device "$CERTIFICATE_DEVICE"
  --tolerance "$TOLERANCE"
  --resume
)
if [[ -n "$PROVENANCE_MANIFEST" ]]; then
  ARGS+=(--provenance_manifest "$PROVENANCE_MANIFEST")
fi
if [[ "$PROTOCOL" == "atwgnns_mptp" ]]; then
  ARGS+=(--require_atwgnns_provenance)
fi
if [[ -n "$LEGACY_CHECKPOINT" ]]; then
  ARGS+=(--legacy_checkpoint "$LEGACY_CHECKPOINT")
fi

echo "[run] Exact Join-Tensor ablation"
echo "[run] data=$DATA_ROOT"
echo "[run] output=$OUTPUT_DIR"
echo "[run] seed=$SEED epochs=$EPOCHS device=$DEVICE"

"$PYTHON_BIN" -m join_tensor_ablation.experiment "${ARGS[@]}" \
  2>&1 | tee -a "$OUTPUT_DIR/console.log"

echo "[done] Appendix table: $OUTPUT_DIR/appendix_tensor_ablation.md"
echo "[done] LaTeX table:    $OUTPUT_DIR/appendix_tensor_ablation.tex"
