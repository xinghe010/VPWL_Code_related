import argparse
import math
import random
from collections import defaultdict

from .io import read_json, write_json


def dcg(labels):
    return sum((2 ** label - 1) / math.log2(index + 2) for index, label in enumerate(labels))


def percentile(values, probability):
    if not values:
        return 0.0
    values = sorted(values)
    position = (len(values) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(values[lower])
    weight = position - lower
    return float(values[lower] * (1.0 - weight) + values[upper] * weight)


def bootstrap_ci(per_problem, metric_names, n_boot, seed):
    if n_boot <= 0 or not per_problem:
        return {}
    rng = random.Random(seed)
    distributions = {name: [] for name in metric_names}
    for _ in range(n_boot):
        sample = [per_problem[rng.randrange(len(per_problem))] for _ in per_problem]
        for name in metric_names:
            distributions[name].append(sum(row[name] for row in sample) / len(sample))
    return {
        name: {
            "low": percentile(values, 0.025),
            "high": percentile(values, 0.975),
        }
        for name, values in distributions.items()
    }


def evaluate(payload, ranking_ks, candidate_ks):
    per_problem = []
    for problem, items in payload["rankings"].items():
        if not items:
            continue
        total_positives = int(items[0].get("num_total_positives", sum(int(x.get("label", 0)) for x in items)))
        total_positives = max(1, total_positives)
        candidate_items = sorted(
            items,
            key=lambda item: int(item.get("candidate_rank") or 10 ** 9),
        )
        ranked_items = sorted(items, key=lambda item: float(item["score"]), reverse=True)
        candidate_labels = [int(item.get("label", 0)) for item in candidate_items]
        labels = [int(item.get("label", 0)) for item in ranked_items]
        row = {"problem": problem, "num_total_positives": total_positives}
        for k in candidate_ks:
            row[f"candidate_recall@{k}"] = sum(candidate_labels[:k]) / total_positives
        for k in ranking_ks:
            row[f"recall@{k}"] = sum(labels[:k]) / total_positives
            row[f"hit@{k}"] = float(any(labels[:k]))
        reciprocal_rank = 0.0
        for rank, label in enumerate(labels, start=1):
            if label:
                reciprocal_rank = 1.0 / rank
                break
        row["mrr"] = reciprocal_rank
        ideal = [1] * total_positives + [0] * max(0, len(labels) - total_positives)
        row["ndcg"] = dcg(labels) / max(1e-12, dcg(ideal[:len(labels)]))
        per_problem.append(row)

    metric_names = [f"candidate_recall@{k}" for k in candidate_ks]
    metric_names += [f"recall@{k}" for k in ranking_ks]
    metric_names += [f"hit@{k}" for k in ranking_ks]
    metric_names += ["mrr", "ndcg"]
    overall = {
        name: sum(row[name] for row in per_problem) / max(1, len(per_problem))
        for name in metric_names
    }
    overall["groups"] = len(per_problem)
    overall["zero_candidate_positive_groups"] = sum(
        row[f"candidate_recall@{max(candidate_ks)}"] == 0 for row in per_problem
    )
    return overall, per_problem, metric_names


def normalize_payload(payload, source_path):
    if isinstance(payload, dict):
        return payload
    grouped = defaultdict(list)
    for row in payload:
        grouped[row["problem"]].append({
            "premise": row["prem_name"],
            "score": float(row.get("retrieval_score", 0.0)),
            "retrieval_score": float(row.get("retrieval_score", 0.0)),
            "candidate_rank": int(row.get("candidate_rank", 0)),
            "label": int(row.get("label", 0)),
            "num_total_positives": int(row.get("num_total_positives", row.get("label", 0))),
        })
    split = payload[0].get("candidate_retriever", "lexical") if payload else "unknown"
    return {
        "split": source_path,
        "method": split,
        "candidate_retriever": split,
        "rankings": dict(grouped),
    }


def main():
    parser = argparse.ArgumentParser(description="Compute non-oracle end-to-end premise retrieval metrics.")
    parser.add_argument("--rankings_json", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--ranking_ks", nargs="+", type=int, default=[1, 10, 32])
    parser.add_argument("--candidate_ks", nargs="+", type=int, default=[32, 64, 128, 256])
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    payload = normalize_payload(read_json(args.rankings_json), args.rankings_json)
    overall, per_problem, metric_names = evaluate(payload, args.ranking_ks, args.candidate_ks)
    result = {
        "split": payload.get("split"),
        "method": payload.get("method", "model"),
        "candidate_retriever": payload.get("candidate_retriever"),
        "overall": overall,
        "bootstrap_ci": bootstrap_ci(per_problem, metric_names, args.bootstrap, args.seed),
        "per_problem": per_problem,
    }
    write_json(result, args.output_json)
    print({"split": result["split"], "method": result["method"], **overall})


if __name__ == "__main__":
    main()
