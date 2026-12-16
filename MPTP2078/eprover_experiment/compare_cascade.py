import argparse
import json
import math
import random
from pathlib import Path

from .common import atomic_write_json


def exact_mcnemar_p(ours_only, baseline_only):
    discordant = int(ours_only) + int(baseline_only)
    if discordant == 0:
        return 1.0
    tail = min(int(ours_only), int(baseline_only))
    probability = sum(
        math.comb(discordant, index) for index in range(tail + 1)
    ) / (2 ** discordant)
    return min(1.0, 2.0 * probability)


def paired_bootstrap_interval(differences, samples=10000, seed=42):
    if not differences:
        return 0.0, 0.0
    rng = random.Random(seed)
    n = len(differences)
    estimates = []
    for _ in range(samples):
        estimates.append(
            sum(differences[rng.randrange(n)] for _ in range(n)) / n
        )
    estimates.sort()
    low = estimates[int(0.025 * (samples - 1))]
    high = estimates[int(0.975 * (samples - 1))]
    return low, high


def compare_results(ours, baseline, bootstrap_samples=10000, seed=42):
    ours_names = set(ours)
    baseline_names = set(baseline)
    if ours_names != baseline_names:
        raise RuntimeError(
            "paired comparison requires exactly the same theorem IDs: "
            f"ours={len(ours_names)} baseline={len(baseline_names)}"
        )
    both = ours_only = baseline_only = neither = 0
    differences = []
    for name in sorted(ours_names):
        ours_solved = bool(ours[name].get("proved"))
        baseline_solved = bool(baseline[name].get("proved"))
        differences.append(int(ours_solved) - int(baseline_solved))
        if ours_solved and baseline_solved:
            both += 1
        elif ours_solved:
            ours_only += 1
        elif baseline_solved:
            baseline_only += 1
        else:
            neither += 1
    low, high = paired_bootstrap_interval(
        differences, samples=bootstrap_samples, seed=seed
    )
    total = len(ours_names)
    return {
        "schema_version": 1,
        "test": "two-sided exact McNemar on paired theorem outcomes",
        "total": total,
        "both_solved": both,
        "ours_only": ours_only,
        "baseline_only": baseline_only,
        "neither_solved": neither,
        "ours_solved": both + ours_only,
        "baseline_solved": both + baseline_only,
        "absolute_solved_difference": ours_only - baseline_only,
        "paired_rate_difference": (
            (ours_only - baseline_only) / total if total else 0.0
        ),
        "paired_bootstrap95_low": low,
        "paired_bootstrap95_high": high,
        "bootstrap_samples": int(bootstrap_samples),
        "mcnemar_exact_p": exact_mcnemar_p(ours_only, baseline_only),
        "claim_boundary": (
            "The test is valid only when both result files use the same theorem set, "
            "E Prover binary, strategy, K cascade, and resource limits."
        ),
    }


def build_parser():
    parser = argparse.ArgumentParser(description="Paired comparison of cascade outcomes.")
    parser.add_argument("--ours-results", required=True)
    parser.add_argument("--baseline-results", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main():
    args = build_parser().parse_args()
    ours = json.loads(Path(args.ours_results).read_text(encoding="utf-8"))
    baseline = json.loads(Path(args.baseline_results).read_text(encoding="utf-8"))
    payload = compare_results(
        ours,
        baseline,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    atomic_write_json(payload, args.output_json)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
