import argparse
import json
import random
from collections import defaultdict

from .statistics_utils import binary_metrics, mcnemar_exact, ranking_metrics


def load_preds(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _quantile(values, fraction):
    ordered = sorted(values)
    return ordered[int(round(fraction * (len(ordered) - 1)))]


def paired_ranking_bootstrap(
    y_true,
    ours_scores,
    baseline_scores,
    group_ids,
    n_boot=10000,
    seed=42,
    primary_k=128,
):
    grouped = defaultdict(list)
    for index, group_id in enumerate(group_ids):
        grouped[int(group_id)].append(index)
    groups = sorted(grouped)
    if not groups or n_boot <= 0:
        return {}
    rng = random.Random(seed)
    mrr_delta = []
    recall_delta = []
    for _ in range(n_boot):
        sampled_y = []
        sampled_ours = []
        sampled_baseline = []
        sampled_groups = []
        for new_group_id in range(len(groups)):
            group_id = rng.choice(groups)
            for index in grouped[group_id]:
                sampled_y.append(y_true[index])
                sampled_ours.append(ours_scores[index])
                sampled_baseline.append(baseline_scores[index])
                sampled_groups.append(new_group_id)
        ours = ranking_metrics(
            sampled_y, sampled_ours, sampled_groups, ks=(primary_k,)
        )
        baseline = ranking_metrics(
            sampled_y, sampled_baseline, sampled_groups, ks=(primary_k,)
        )
        mrr_delta.append(ours["mrr"] - baseline["mrr"])
        recall_delta.append(
            ours[f"recall@{primary_k}"]
            - baseline[f"recall@{primary_k}"]
        )
    return {
        "mrr_delta": {
            "low": _quantile(mrr_delta, 0.025),
            "high": _quantile(mrr_delta, 0.975),
            "mean": sum(mrr_delta) / len(mrr_delta),
        },
        f"recall@{primary_k}_delta": {
            "low": _quantile(recall_delta, 0.025),
            "high": _quantile(recall_delta, 0.975),
            "mean": sum(recall_delta) / len(recall_delta),
        },
        "n_boot": n_boot,
        "groups": len(groups),
    }


def main():
    parser = argparse.ArgumentParser(description="Compare two prediction files with McNemar exact test.")
    parser.add_argument("--ours", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mrr_noninferiority_margin", type=float, default=0.005)
    parser.add_argument("--recall10_noninferiority_margin", type=float, default=0.005)
    parser.add_argument("--primary_k", type=int, default=128)
    parser.add_argument(
        "--ks", nargs="+", type=int,
        default=[32, 64, 128, 256, 512, 1024],
    )
    args = parser.parse_args()
    ours = load_preds(args.ours)
    base = load_preds(args.baseline)
    if ours.get("test_split_sha256") != base.get("test_split_sha256"):
        raise ValueError("Prediction files use different test split hashes.")
    if not ours.get("test_split_sha256"):
        raise ValueError("Prediction files are missing the test split hash.")
    if ours.get("protocol_manifest_sha256") != base.get(
        "protocol_manifest_sha256"
    ):
        raise ValueError("Prediction files use different protocol manifests.")
    if not ours.get("protocol_manifest_sha256"):
        raise ValueError("Prediction files are missing the protocol hash.")
    ours_ids = ours.get("raw_example_ids") or list(range(len(ours["y_true"])))
    base_ids = base.get("raw_example_ids") or list(range(len(base["y_true"])))
    if set(ours_ids) != set(base_ids):
        raise ValueError(
            "Prediction files cover different raw examples; comparison would "
            "not be paired on the same test set."
        )
    ours_index = {raw_id: index for index, raw_id in enumerate(ours_ids)}
    base_index = {raw_id: index for index, raw_id in enumerate(base_ids)}
    ordered_ids = sorted(ours_index)

    def aligned(payload, index, key):
        return [payload[key][index[raw_id]] for raw_id in ordered_ids]

    y_true = aligned(ours, ours_index, "y_true")
    base_y = aligned(base, base_index, "y_true")
    if y_true != base_y:
        raise ValueError("Prediction labels differ for aligned raw examples.")
    group_ids = aligned(ours, ours_index, "group_ids")
    base_groups = aligned(base, base_index, "group_ids")
    if group_ids != base_groups:
        raise ValueError("Prediction group IDs differ for aligned raw examples.")
    ours_pred = aligned(ours, ours_index, "y_pred")
    base_pred = aligned(base, base_index, "y_pred")
    ours_scores = aligned(ours, ours_index, "scores")
    base_scores = aligned(base, base_index, "scores")
    ours_correct = [y == p for y, p in zip(y_true, ours_pred)]
    base_correct = [y == p for y, p in zip(y_true, base_pred)]
    ours_ranking = ranking_metrics(
        y_true, ours_scores, group_ids, ks=args.ks
    )
    baseline_ranking = ranking_metrics(
        y_true, base_scores, group_ids, ks=args.ks
    )
    paired_bootstrap = paired_ranking_bootstrap(
        y_true,
        ours_scores,
        base_scores,
        group_ids,
        n_boot=args.bootstrap,
        seed=args.seed,
        primary_k=args.primary_k,
    )
    noninferiority = {}
    if paired_bootstrap:
        noninferiority = {
            "mrr": {
                "margin": args.mrr_noninferiority_margin,
                "passed": paired_bootstrap["mrr_delta"]["low"]
                > -args.mrr_noninferiority_margin,
            },
            f"recall@{args.primary_k}": {
                "margin": args.recall10_noninferiority_margin,
                "passed": paired_bootstrap[
                    f"recall@{args.primary_k}_delta"
                ]["low"]
                > -args.recall10_noninferiority_margin,
            },
        }
    result = {
        "paired_examples": len(ordered_ids),
        "ours_metrics": binary_metrics(y_true, ours_pred, ours_scores),
        "baseline_metrics": binary_metrics(y_true, base_pred, base_scores),
        "ours_ranking": ours_ranking,
        "baseline_ranking": baseline_ranking,
        "mcnemar_exact": mcnemar_exact(ours_correct, base_correct),
        "paired_group_bootstrap": paired_bootstrap,
        "noninferiority": noninferiority,
    }
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
