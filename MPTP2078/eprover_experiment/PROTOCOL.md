# E Prover Protocol

## Primary objects

The primary neural object is the checkpoint produced by the parent
`MPTP2078_AAAI_BINARY_CLASSIFICATION` binary experiment. This experiment is a
downstream premise-ranking and ATP-feedback evaluation, not a new binary model.

## Fixed-K definition

For theorem `q`, let `R_q` be the model ranking of the local axioms in its
`chainy` file. For each requested K, independently construct a temporary FOF
problem containing `R_q[:K]` and the conjecture, and run:

```text
eprover --satauto-schedule --free-numbers -s -R -p \
  --cpu-limit=10 --memory-limit=10000 --tstp-format problem.p
```

The K calls are independent. A proof at K=64 does not imply a proof at K=128
in the stored results, although the selected axiom set is nested.

## Feedback rounds

Round 1 uses the validation-selected binary checkpoint with no retraining.
After each round, the proof trace is parsed for axiom names referenced through
TSTP `file(..., axiom_name)` annotations. Each theorem contributes the proof
from its smallest successful K, matching the one-proof-per-problem behavior of
cascade-style feedback while retaining independent fixed-K measurements. Its
cited axioms become positive feedback. The current top-ranked axioms that were
not cited become proof-relative hard negatives. They are not claimed to be
logically irrelevant; they were simply not observed in the available proof.

For the next round, the previous checkpoint is fine-tuned on accumulated proof
feedback plus replay samples from the original binary training set. The update
uses a fixed number of epochs and learning rate. Original binary validation is
reported as a monitoring signal only. No E Prover test count is used for model
or epoch selection.

## Reported metrics

For each K:

```text
round_solved[r,K] = set of theorem IDs proved in round r at fixed K
best_single[K] = max_r |round_solved[r,K]|
union_10[K] = |union_{r=1..10} round_solved[r,K]|
```

`union_10[K]` must never be computed by summing round counts. The package also
reports Wilson 95% intervals for the union rate, status counts, proof time and
all theorem ID sets needed for auditing.

## Claim boundary

The single-round result is a downstream ATP result for one validation-selected
checkpoint. The best single round is a descriptive post-hoc maximum over the
ten fixed rounds. The ten-round union is a feedback-loop coverage measure and
must not be described as the success rate of one final model.

## Original cascade compatibility profile

The separate `original_cascade` profile is provided for comparison with the
historical MPTP2078 experiments. It uses sequential first-success stages at
`K = 32, 64, 128, 256, 512, 1024`, complete-base replay, proof-positive sample
weights, and pairwise ranking loss.

Round 0 is evaluated before any feedback from the 280 benchmark problems.
Rounds 1--10 are explicitly transductive. When the historical bootstrap asset
is enabled, Round 1 also uses proof feedback for 230 benchmark conjectures.
These two objects must occupy separate rows or clearly separated columns in a
paper table.

The fixed-K and cascade profiles answer different questions:

```text
fixed-K: Did E Prover solve the theorem in an independent run with exactly the
         first min(K, candidate_count) ranked premises?

cascade: At which first stage did the sequential proving schedule solve it?
```

Only results produced with the same profile may be used for direct method
comparisons.
