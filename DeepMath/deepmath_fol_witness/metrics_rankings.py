import argparse
from collections import defaultdict

from .io import read_json, write_json
from .statistics_utils import ranking_group_bootstrap_ci, ranking_metrics


def main():
    parser = argparse.ArgumentParser(description="Compute theorem-level ranking metrics from exported ranking JSON.")
    parser.add_argument("--rankings_json", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--ks", nargs="+", type=int, default=[32, 64, 128, 256, 512, 1024])
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    payload = read_json(args.rankings_json)
    y_true = []
    scores = []
    group_ids = []
    grouped_sizes = {}

    for gid, (problem, items) in enumerate(payload["rankings"].items()):
        grouped_sizes[problem] = len(items)
        for item in items:
            y_true.append(int(item.get("label", 0)))
            scores.append(float(item["score"]))
            group_ids.append(gid)

    result = {
        "split": payload.get("split"),
        "method": payload.get("method", "model"),
        "num_problems": len(payload["rankings"]),
        "candidate_pool_size": {
            "min": min(grouped_sizes.values()) if grouped_sizes else 0,
            "max": max(grouped_sizes.values()) if grouped_sizes else 0,
            "mean": sum(grouped_sizes.values()) / max(1, len(grouped_sizes)),
        },
        "ranking": ranking_metrics(y_true, scores, group_ids, ks=args.ks),
        "ranking_group_bootstrap95": ranking_group_bootstrap_ci(
            y_true,
            scores,
            group_ids,
            ks=args.ks,
            n_boot=args.bootstrap,
            seed=args.seed,
        ),
        "bootstrap_unit": "conjecture_group",
    }
    write_json(result, args.output_json)
    print(result)


if __name__ == "__main__":
    main()
