# Current MPTP2078 LPWL -> E Prover Experiment

This directory is an additive downstream experiment for the already completed
binary-classification run in the parent project. It uses the **current**
`lpwl_v72` package in the parent directory. It does not import the older
`v7_2_MPTP2078_loop` implementation.

## What is reused

- the exact checkpoint selected from the completed binary experiment;
- the original FOL formula parser and graph encoder;
- the current typed intra-formula message passing;
- the current six typed cross-formula relations;
- the current structured unification layer;
- the current literal-witness pooling and cross-attention;
- the current variable policy recorded beside the checkpoint.

The four method files protected by `FROZEN_METHOD_SHA256.json` are not modified.

## What is evaluated

For every one of the 280 MPTP2078 provable test problems, the current model
ranks all local `chainy` axioms. E Prover is then called independently at:

```text
K = 64, 128, 256, 512, 1024
```

The evaluator never copies a successful small-K result to a larger K. Every
cell is an independent E Prover call with the same timeout and strategy.

After round 1, successful proofs are used to construct proof-relative feedback.
For comparability with cascade-style feedback, each theorem and round contributes
only the proof from its smallest successful K. Used axioms are positive examples
and high-ranked, unobserved axioms are hard negatives. Rounds 2--10 fine-tune the
preceding checkpoint with a fixed budget and replay samples from the original
binary training set. E Prover test outcomes are not used to select a checkpoint;
binary validation is monitored only during feedback training.

The final table reports, for each K:

- round-1 solved count;
- best single-round solved count and its round;
- ten-round union of theorem IDs solved at that K.

The union is a set union, never the sum of round counts.

## Required server paths

The project directory must remain together with its parent `lpwl_v72` package.
You also need:

```text
DATA_ROOT/
  node_dict.pkl
  statements
  train/raw/train.json
  valid/raw/valid.json

BENCH_ROOT/
  dataset/MPTP2078-master/chainy/
  dataset/D0/test_problems_provable.json
```

The binary checkpoint is discovered from:

```text
results_binary_5seeds/seed_*/best_validation_acc.pt
```

The selection rule is maximum **binary validation accuracy**, never E Prover
test performance. Use `CHECKPOINT=/path/to/best_validation_acc.pt` to override
this explicit selection.

## One-click foreground run

From the parent project directory:

```bash
cd /home/icdc/dataset_why/MPTP2078_AAAI_BINARY_CLASSIFICATION
export DATA_ROOT=/path/to/the/completed/binary/data/root
export BENCH_ROOT="/home/icdc/dataset_why/E prover"
export EPROVER_BIN="/home/icdc/dataset_why/E prover/baselines/ATPboost-master/eprover"
export BINARY_RESULTS_ROOT="$PWD/results_binary_5seeds"
export DEVICE=cuda
export EVAL_WORKERS=4
bash eprover_experiment/run_10rounds.sh
```

The script runs in the foreground and prints ranking, E Prover, feedback and
training progress. It can be interrupted and resumed with the same command;
the protocol manifest prevents accidental changes to K, timeout, binary,
checkpoint or test set.

For a smoke test, use a separate work directory and add `--problem-limit 1`
by invoking the Python modules directly. Do not mix smoke output with the
publishable 280-problem run.

## Outputs

```text
results_eprover_10round/
  run_manifest.json
  preflight.json
  round_01/
    rankings_1024.json
    fixed_k/evaluation_results.json
    fixed_k/fixed_k_summary.json
    round_manifest.json
  ...
  round_10/
  feedback/feedback_through_round_*.json
  checkpoints/round_02.pt ... round_10.pt
  summary/final_summary.json
  summary/paper_table.csv
  summary/paper_table.md
  summary/per_round_counts.csv
```

The per-problem JSON intentionally omits the repeated selected-premise lists;
the ranking files already contain them. This keeps ten-round storage bounded.

## Historical cascade protocol

`run_original_protocol_10rounds.sh` restores the protocol used by the earlier
high-coverage experiments without changing the frozen LPWL method files:

```text
K cascade: 32 -> 64 -> 128 -> 256 -> 512 -> 1024
E Prover budget: 10 seconds for each attempted stage
Round 1: 100 epochs
Rounds 2--10: 20 epochs each
Training corpus: complete binary training split + cumulative proof feedback
Loss: weighted cross entropy + 0.2 * pairwise margin ranking loss
Proof-positive weight: 2.0
Learning rate: 1e-3
Seed: 42
```

The cascade stops at the first successful K. A result reported at cascade K
means that the theorem was first proved at some stage no larger than K. It is
not an independent fixed-K measurement.

Logical entailment is monotone: if `Gamma_32` is a subset of `Gamma_64`, then
`Gamma_32 |= C` implies `Gamma_64 |= C`. Finite-time prover success is a
different object. Adding premises can enlarge the search space, so E Prover may
find a proof with 32 premises and fail to find it with 64 premises within the
same time limit. The code never copies a small-K success into an independent
large-K result.

### One-click historical run

```bash
cd /home/icdc/dataset_why/MPTP2078_AAAI_BINARY_CLASSIFICATION
export DATA_ROOT=/path/to/the/completed/binary/data/root
export BENCH_ROOT="/home/icdc/dataset_why/E prover"
export EPROVER_BIN="/home/icdc/dataset_why/E prover/baselines/ATPboost-master/eprover"
export BINARY_RESULTS_ROOT="$PWD/results_binary_5seeds"
export DEVICE=cuda
export EVAL_WORKERS=1
bash eprover_experiment/run_original_protocol_10rounds.sh
```

The default uses the bundled historical Round-1 bootstrap artifact and fresh
random initialization for Round 1. Both choices are recorded in the manifest.
For a feedback-free online bootstrap instead:

```bash
export USE_LEGACY_BOOTSTRAP=0
export WORK_DIR="$PWD/results_eprover_online_bootstrap_seed42"
bash eprover_experiment/run_original_protocol_10rounds.sh
```

Primary outputs:

```text
results_eprover_original_cascade_seed42/
  run_manifest.json
  round_00/                 # no-feedback binary checkpoint
  round_01/ ... round_10/   # transductive feedback rounds
  checkpoints/
  feedback/
  summary/final_summary.json
  summary/paper_table.csv
  summary/paper_table.md
  summary/per_round_counts.csv
```

`best_single_count` is the best one-round cascade count. The ten-round value is
the set union of solved theorem IDs, not a sum and not the result of one final
model. No code can guarantee recovery of a previous solved count; comparable
claims require the same theorem list, bootstrap, model, E Prover binary,
strategy, K cascade, time limit and hardware policy.

For a paired comparison with a baseline produced under the same protocol:

```bash
python -m eprover_experiment.compare_cascade \
  --ours-results results_eprover_original_cascade_seed42/round_09/cascade/cascade_results.json \
  --baseline-results /path/to/baseline/cascade_results.json \
  --output-json results_eprover_original_cascade_seed42/summary/paired_baseline.json
```

The comparison reports the exact two-sided McNemar test and a paired bootstrap
95% interval over theorem-level success differences.
