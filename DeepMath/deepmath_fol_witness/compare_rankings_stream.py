import argparse
import json
import random
from collections import defaultdict


def _theorem_metrics(record, ks):
    labels = [int(item.get("label", 0)) for item in record["items"]]
    positives = int(record.get("positive_count", sum(labels)))
    first = next(
        (index for index, label in enumerate(labels, start=1) if label), None
    )
    output = {"mrr": 0.0 if first is None else 1.0 / first}
    for k in ks:
        output[f"recall@{k}"] = sum(labels[:k]) / max(1, positives)
    return output


def _interval(values, rng, n_boot):
    means = []
    for _ in range(n_boot):
        sample = [rng.choice(values) for _ in range(len(values))]
        means.append(sum(sample) / len(sample))
    means.sort()
    return {
        "mean": sum(values) / len(values),
        "low": means[int(0.025 * (len(means) - 1))],
        "high": means[int(0.975 * (len(means) - 1))],
        "n_boot": n_boot,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Paired theorem bootstrap for two ranking JSONL files."
    )
    parser.add_argument("--ours", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument(
        "--ks", nargs="+", type=int,
        default=[32, 64, 128, 256, 512, 1024],
    )
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    deltas = defaultdict(list)
    problems = 0
    with open(args.ours, "r", encoding="utf-8") as ours_handle, open(
        args.baseline, "r", encoding="utf-8"
    ) as baseline_handle:
        while True:
            ours_line = ours_handle.readline()
            baseline_line = baseline_handle.readline()
            if not ours_line and not baseline_line:
                break
            if not ours_line or not baseline_line:
                raise ValueError("ranking files have different lengths")
            ours = json.loads(ours_line)
            baseline = json.loads(baseline_line)
            if ours["problem"] != baseline["problem"]:
                raise ValueError("ranking files have different theorem order")
            ours_premises = {item["premise"] for item in ours["items"]}
            baseline_premises = {item["premise"] for item in baseline["items"]}
            if ours_premises != baseline_premises:
                raise ValueError(
                    f"candidate pool mismatch for {ours['problem']}"
                )
            ours_metrics = _theorem_metrics(ours, args.ks)
            baseline_metrics = _theorem_metrics(baseline, args.ks)
            for name in ours_metrics:
                deltas[name].append(
                    ours_metrics[name] - baseline_metrics[name]
                )
            problems += 1
    rng = random.Random(args.seed)
    output = {
        "paired_problems": problems,
        "delta_ours_minus_baseline": {
            name: _interval(values, rng, args.bootstrap)
            for name, values in deltas.items()
        },
    }
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
