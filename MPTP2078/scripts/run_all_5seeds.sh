#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_ROOT="${DATA_ROOT:?Set DATA_ROOT to the MPTP2078 dataset directory}"
RESULTS_DIR="${RESULTS_DIR:-$PROJECT_ROOT/results_binary_5seeds}"
PROTOCOL="${PROTOCOL:-legacy_v72}"
PROVENANCE_MANIFEST="${PROVENANCE_MANIFEST:-}"
DEVICE="${DEVICE:-cuda}"
EPOCHS="${EPOCHS:-200}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-0}"
HIDDEN="${HIDDEN:-256}"
LAYERS="${LAYERS:-3}"
LR="${LR:-0.001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0001}"
LR_STEP="${LR_STEP:-50}"
LR_GAMMA="${LR_GAMMA:-0.5}"
DROPOUT="${DROPOUT:-0.1}"
TYPE_DIM="${TYPE_DIM:-16}"
N_RULES="${N_RULES:-8}"
RUN_TAG_PREFIX="${RUN_TAG_PREFIX:-lpwl_v72_frozen}"
SEEDS_TEXT="${SEEDS:-0 1 42 123 2025}"
read -r -a SEED_ARRAY <<< "$SEEDS_TEXT"

if [[ "${#SEED_ARRAY[@]}" -ne 5 ]]; then
  echo "SEEDS must contain exactly five independent seeds" >&2
  exit 2
fi

"$PYTHON_BIN" tools/preflight.py --device "$DEVICE"

AUDIT_ARGS=(
  --data_root "$DATA_ROOT"
  --protocol "$PROTOCOL"
  --output "$RESULTS_DIR/protocol_audit.json"
)
TRAIN_PROTOCOL_ARGS=(--protocol "$PROTOCOL")
if [[ -n "$PROVENANCE_MANIFEST" ]]; then
  AUDIT_ARGS+=(--provenance_manifest "$PROVENANCE_MANIFEST")
  TRAIN_PROTOCOL_ARGS+=(--provenance_manifest "$PROVENANCE_MANIFEST")
fi
if [[ "$PROTOCOL" == "atwgnns_mptp" ]]; then
  AUDIT_ARGS+=(--require_atwgnns_provenance)
  TRAIN_PROTOCOL_ARGS+=(--require_atwgnns_provenance)
fi

mkdir -p "$RESULTS_DIR"
"$PYTHON_BIN" tools/audit_protocol.py "${AUDIT_ARGS[@]}"

for SEED in "${SEED_ARRAY[@]}"; do
  echo "============================================================"
  echo "LPWL binary classification: seed=$SEED"
  echo "============================================================"
  "$PYTHON_BIN" -m lpwl_v72.main \
    --data_root "$DATA_ROOT" \
    --results_dir "$RESULTS_DIR" \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --hidden "$HIDDEN" \
    --layers "$LAYERS" \
    --lr "$LR" \
    --weight_decay "$WEIGHT_DECAY" \
    --lr_step "$LR_STEP" \
    --lr_gamma "$LR_GAMMA" \
    --dropout "$DROPOUT" \
    --type_dim "$TYPE_DIM" \
    --n_rules "$N_RULES" \
    --num_workers "$NUM_WORKERS" \
    --seed "$SEED" \
    --device "$DEVICE" \
    --tag "${RUN_TAG_PREFIX}_seed${SEED}" \
    "${TRAIN_PROTOCOL_ARGS[@]}"
done

EXPECTED_SEEDS="$(IFS=,; echo "${SEED_ARRAY[*]}")"
"$PYTHON_BIN" tools/aggregate_runs.py \
  --results_dir "$RESULTS_DIR" \
  --expected_seeds "$EXPECTED_SEEDS"

echo "Final paper-ready files: $RESULTS_DIR/aggregate"
