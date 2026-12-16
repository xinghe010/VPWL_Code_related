# Historical bootstrap feedback

`formula_exact_join_seed42_round1_feedback.json` is copied without modification
from:

```text
formula_exact_join_seed42/round_data/round_1/train/raw/train.json
```

Provenance:

```text
SHA-256: fb02141205311801ea4dfbee7f7ffd96cf521f92db1d9fa3d1ab5aa43a9e8dcc
Rows: 3,068
Unique benchmark conjectures: 230
Positive rows: 1,383
Negative rows: 1,685
```

This artifact contains proof feedback derived from the same fixed 280-problem
MPTP2078 benchmark used by the cascade experiment. It is therefore
**transductive benchmark feedback**, not held-out training data. The original
protocol runner hashes and records this file in `run_manifest.json`.

Use `USE_LEGACY_BOOTSTRAP=1` only when reproducing the historical feedback
protocol. Set `USE_LEGACY_BOOTSTRAP=0` to evaluate the binary checkpoint as
Round 0 and construct fresh online bootstrap feedback from that run.
