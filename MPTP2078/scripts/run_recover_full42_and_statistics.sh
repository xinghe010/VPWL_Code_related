#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_SEARCH_ROOT="${DATA_SEARCH_ROOT:-$HOME/dataset_why}"
DATA_ROOT="${DATA_ROOT:-}"
EXPECTED_TEST_SHA256="28f965db4519d9aceeb49fa2865b70ca9ad39d8cc71777e3ec0d98e67fbf8b5d"
FULL_RESULTS_ROOT="${FULL_RESULTS_ROOT:-$PROJECT_ROOT/results_binary_5seeds}"
ABLATION_ROOT="${ABLATION_ROOT:-$PROJECT_ROOT/results_binary_ablation_deadline_seed42}"
DEVICE="${DEVICE:-cuda}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
RUN_TESTS="${RUN_TESTS:-1}"

if [[ -z "$DATA_ROOT" ]]; then
  while IFS= read -r TEST_FILE; do
    TEST_HASH="$(sha256sum "$TEST_FILE" | awk '{print $1}')"
    if [[ "$TEST_HASH" == "$EXPECTED_TEST_SHA256" ]]; then
      DATA_ROOT="$(dirname "$(dirname "$(dirname "$TEST_FILE")")")"
      break
    fi
  done < <(
    find "$DATA_SEARCH_ROOT" -maxdepth 8 -type f \
      -path '*/test/raw/test.json' -print 2>/dev/null
  )
fi

if [[ -z "$DATA_ROOT" || ! -f "$DATA_ROOT/test/raw/test.json" ]]; then
  echo "[error] unable to locate the frozen MPTP2078 data root" >&2
  exit 2
fi
ACTUAL_TEST_SHA256="$(sha256sum "$DATA_ROOT/test/raw/test.json" | awk '{print $1}')"
if [[ "$ACTUAL_TEST_SHA256" != "$EXPECTED_TEST_SHA256" ]]; then
  echo "[error] MPTP2078 test split hash mismatch: $ACTUAL_TEST_SHA256" >&2
  exit 2
fi

MODES=(
  no_cross_attention
  no_edge_type
  no_structured_alignment
  no_literal_pool
  proof_witness_only
  similarity_only
)
for MODE in "${MODES[@]}"; do
  for FILE in summary.json protocol_manifest.json test_predictions.json; do
    PATH_TO_CHECK="$ABLATION_ROOT/$MODE/seed_42/$FILE"
    if [[ ! -f "$PATH_TO_CHECK" ]]; then
      echo "[error] missing ablation artifact: $PATH_TO_CHECK" >&2
      exit 2
    fi
  done
done

for FILE in \
  tools/ablation_significance.py \
  tools/retraining_significance.py \
  scripts/run_deadline_statistics.sh; do
  if [[ ! -f "$PROJECT_ROOT/$FILE" ]]; then
    echo "[error] missing statistics code: $PROJECT_ROOT/$FILE" >&2
    exit 2
  fi
done

echo "[preflight] project=$PROJECT_ROOT"
echo "[preflight] data=$DATA_ROOT"
echo "[preflight] full_results=$FULL_RESULTS_ROOT"
echo "[preflight] ablations=$ABLATION_ROOT"

"$PYTHON_BIN" tools/preflight.py --device "$DEVICE"
if [[ "$RUN_TESTS" == "1" ]]; then
  "$PYTHON_BIN" tests/test_ablation_significance.py -q
fi

FULL_RUN_DIR="$FULL_RESULTS_ROOT/seed_42"
FULL_SUMMARY="$FULL_RUN_DIR/summary.json"
FULL_MANIFEST="$FULL_RUN_DIR/protocol_manifest.json"
FULL_PREDICTIONS="$FULL_RUN_DIR/test_predictions.json"

if [[ -f "$FULL_SUMMARY" && -f "$FULL_MANIFEST" && -f "$FULL_PREDICTIONS" ]]; then
  "$PYTHON_BIN" -c '
import json, sys
summary = json.load(open(sys.argv[1], encoding="utf-8"))
args = summary.get("args", {})
expected = {
    "seed": 42,
    "epochs": 200,
    "batch_size": 32,
    "hidden": 256,
    "layers": 3,
    "lr": 0.001,
    "weight_decay": 0.0001,
    "lr_step": 50,
    "lr_gamma": 0.5,
    "dropout": 0.1,
    "type_dim": 16,
    "n_rules": 8,
    "ablation": "full",
}
bad = [key for key, value in expected.items() if args.get(key) != value]
if summary.get("test_evaluations") != 1 or summary.get("final_test") is None:
    bad.append("final_test")
if bad:
    raise SystemExit("existing Full LPWL seed 42 is incompatible: " + ", ".join(bad))
' "$FULL_SUMMARY"
  echo "[resume] compatible Full LPWL seed 42 already exists"
else
  mkdir -p "$FULL_RESULTS_ROOT"
  export CUDA_VISIBLE_DEVICES="$CUDA_DEVICE"
  echo "[train] recovering Full LPWL seed 42 (200 epochs)"
  "$PYTHON_BIN" -m lpwl_v72.main \
    --data_root "$DATA_ROOT" \
    --protocol legacy_v72 \
    --results_dir "$FULL_RESULTS_ROOT" \
    --epochs 200 \
    --batch_size 32 \
    --hidden 256 \
    --layers 3 \
    --lr 0.001 \
    --weight_decay 0.0001 \
    --lr_step 50 \
    --lr_gamma 0.5 \
    --dropout 0.1 \
    --type_dim 16 \
    --n_rules 8 \
    --num_workers 0 \
    --seed 42 \
    --device "$DEVICE" \
    --ablation full \
    --tag recovered_full_lpwl_seed42 \
    2>&1 | tee "$PROJECT_ROOT/recovered_full_seed42_console.log"
fi

for FILE in "$FULL_SUMMARY" "$FULL_MANIFEST" "$FULL_PREDICTIONS"; do
  if [[ ! -f "$FILE" ]]; then
    echo "[error] Full LPWL recovery did not create $FILE" >&2
    exit 3
  fi
done

export DATA_ROOT FULL_RESULTS_ROOT ABLATION_ROOT
bash scripts/run_deadline_statistics.sh \
  2>&1 | tee "$PROJECT_ROOT/deadline_statistics.log"

"$PYTHON_BIN" -c '
import json, sys
summary = json.load(open(sys.argv[1], encoding="utf-8"))
test = summary["final_test"]
print("[result] Full LPWL seed 42 ACC={:.6f} F1={:.6f}".format(
    test["acc"], test["f1"]
))
' "$FULL_SUMMARY"

echo "[done] Markdown: $ABLATION_ROOT/statistics_seed42/ablation_significance.md"
echo "[done] LaTeX:    $ABLATION_ROOT/statistics_seed42/ablation_significance.tex"
echo "[done] JSON:     $ABLATION_ROOT/statistics_seed42/ablation_significance.json"
echo "[done] CSV:      $ABLATION_ROOT/statistics_seed42/ablation_significance.csv"
