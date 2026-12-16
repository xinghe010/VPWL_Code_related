import argparse
import json
import math
import random
from collections import defaultdict


def _dcg(labels):
    return sum(
        (2**label - 1) / math.log2(index + 2)
        for index, label in enumerate(labels)
    )


def _interval(values, rng, n_boot):
    means = []
    for _ in range(n_boot):
        sample = [rng.choice(values) for _ in range(len(values))]
        means.append(sum(sample) / len(sample))
    means.sort()
    return {
        "low": means[int(0.025 * (len(means) - 1))],
        "high": means[int(0.975 * (len(means) - 1))],
        "mean": sum(means) / len(means),
        "n_boot": n_boot,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Streaming theorem-grouped ranking metrics for JSONL rankings."
    )
    parser.add_argument("--rankings_jsonl", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument(
        "--ks", nargs="+", type=int,
        default=[32, 64, 128, 256, 512, 1024],
    )
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    per_theorem = defaultdict(list)
    candidate_recalls = []
    pool_sizes = []
    with open(args.rankings_jsonl, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            labels = [int(item.get("label", 0)) for item in record["items"]]
            positives = int(record.get("positive_count", sum(labels)))
            if positives <= 0:
                continue
            pool_sizes.append(len(labels))
            candidate_recalls.append(
                float(record.get("candidate_recall", sum(labels) / positives))
            )
            first = next(
                (index for index, label in enumerate(labels, start=1) if label),
                None,
            )
            per_theorem["mrr"].append(0.0 if first is None else 1.0 / first)
            ideal = [1] * min(positives, len(labels))
            ideal.extend([0] * (len(labels) - len(ideal)))
            ideal_dcg = _dcg(ideal)
            per_theorem["ndcg"].append(
                _dcg(labels) / ideal_dcg if ideal_dcg > 0 else 0.0
            )
            for k in args.ks:
                hits = sum(labels[:k])
                per_theorem[f"recall@{k}"].append(hits / positives)
                per_theorem[f"precision@{k}"].append(hits / max(1, k))

    ranking = {
        name: sum(values) / max(1, len(values))
        for name, values in per_theorem.items()
    }
    ranking["groups"] = len(candidate_recalls)
    rng = random.Random(args.seed)
    confidence = {
        name: _interval(values, rng, args.bootstrap)
        for name, values in per_theorem.items()
        if args.bootstrap > 0
    }
    output = {
        "rankings_jsonl": args.rankings_jsonl,
        "num_problems": len(candidate_recalls),
        "candidate_recall_mean": sum(candidate_recalls)
        / max(1, len(candidate_recalls)),
        "candidate_pool_size": {
            "min": min(pool_sizes, default=0),
            "max": max(pool_sizes, default=0),
            "mean": sum(pool_sizes) / max(1, len(pool_sizes)),
        },
        "ranking": ranking,
        "ranking_group_bootstrap95": confidence,
        "bootstrap_unit": "conjecture_group",
    }
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
