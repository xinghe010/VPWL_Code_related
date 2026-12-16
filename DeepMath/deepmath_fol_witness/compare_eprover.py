import argparse
import json
import os.path as osp
import random

from .statistics_utils import mcnemar_exact
from .holm_correction import holm_adjust


def _load(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_run_manifest(details_path):
    path = osp.join(osp.dirname(details_path), "eprover_run_manifest.json")
    try:
        return _load(path)
    except FileNotFoundError as error:
        raise ValueError(
            f"E Prover details have no verifiable run manifest: {details_path}"
        ) from error


def _solved_by_k(records, k):
    result = {}
    for record in records:
        attempts = {
            int(attempt["topk"]): bool(attempt["solved"])
            for attempt in record["attempts"]
        }
        if k not in attempts:
            raise ValueError(
                f"{record['problem']} has no independent Top-{k} attempt"
            )
        result[record["problem"]] = attempts[k]
    return result


def _paired_delta_ci(ours, baseline, n_boot, seed):
    pairs = list(zip(ours, baseline))
    rng = random.Random(seed)
    deltas = []
    for _ in range(n_boot):
        sample = [rng.choice(pairs) for _ in range(len(pairs))]
        deltas.append(
            sum(int(left) - int(right) for left, right in sample)
            / max(1, len(sample))
        )
    deltas.sort()
    return {
        "mean": sum(deltas) / len(deltas),
        "low": deltas[int(0.025 * (len(deltas) - 1))],
        "high": deltas[int(0.975 * (len(deltas) - 1))],
        "n_boot": n_boot,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Paired statistical comparison of two E Prover evaluations."
    )
    parser.add_argument("--ours_details", required=True)
    parser.add_argument("--baseline_details", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument(
        "--ks", nargs="+", type=int,
        default=[32, 64, 128, 256, 512, 1024],
    )
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ours_records = _load(args.ours_details)
    baseline_records = _load(args.baseline_details)
    ours_manifest = _load_run_manifest(args.ours_details)
    baseline_manifest = _load_run_manifest(args.baseline_details)
    ours_protocol = {
        key: value for key, value in ours_manifest.items() if key != "rankings"
    }
    baseline_protocol = {
        key: value
        for key, value in baseline_manifest.items()
        if key != "rankings"
    }
    if ours_protocol != baseline_protocol:
        raise ValueError(
            "E Prover comparisons use different binaries, statement corpora, "
            "Top-K values, strategies, timeouts, or resource settings"
        )
    ours_problems = {record["problem"] for record in ours_records}
    baseline_problems = {record["problem"] for record in baseline_records}
    if ours_problems != baseline_problems:
        raise ValueError("E Prover evaluations cover different theorem sets")
    problems = sorted(ours_problems)

    comparisons = {}
    for k in args.ks:
        ours_map = _solved_by_k(ours_records, k)
        baseline_map = _solved_by_k(baseline_records, k)
        ours = [ours_map[problem] for problem in problems]
        baseline = [baseline_map[problem] for problem in problems]
        comparisons[str(k)] = {
            "ours_solved": sum(ours),
            "baseline_solved": sum(baseline),
            "absolute_rate_delta": (
                sum(ours) - sum(baseline)
            ) / max(1, len(problems)),
            "mcnemar_exact": mcnemar_exact(ours, baseline),
            "paired_bootstrap_delta95": _paired_delta_ci(
                ours, baseline, args.bootstrap, args.seed + k
            ),
        }

    holm_records = holm_adjust(
        [
            {
                "source": "ours_vs_baseline",
                "topk": int(k),
                "p_value": comparison["mcnemar_exact"]["p_value"],
                "test": "McNemar exact on paired theorem outcomes",
            }
            for k, comparison in comparisons.items()
        ],
        alpha=0.05,
    )
    holm_by_k = {str(record["topk"]): record for record in holm_records}
    for k, comparison in comparisons.items():
        comparison["mcnemar_exact"]["holm_adjusted_p_within_comparison"] = (
            holm_by_k[k]["holm_adjusted_p"]
        )
        comparison["mcnemar_exact"]["reject_holm_0.05"] = holm_by_k[k][
            "reject_at_alpha"
        ]

    output = {
        "paired_problems": len(problems),
        "controlled_protocol": ours_protocol,
        "ranking_sha256": {
            "ours": ours_manifest["rankings"]["sha256"],
            "baseline": baseline_manifest["rankings"]["sha256"],
        },
        "comparisons": comparisons,
        "multiple_comparison_control": {
            "method": "Holm step-down",
            "alpha": 0.05,
            "family": "all requested Top-K McNemar tests in this comparison",
            "comparisons": holm_records,
        },
    }
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
