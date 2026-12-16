import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eprover_experiment.common import atomic_write_json, sha256_file
from lpwl_v72.metrics import binary_metrics
from lpwl_v72.protocol import load_pairs, resolve_split_file


def _percentile_interval(values):
    array = np.asarray(values, dtype=np.float64)
    return {
        "low": float(np.percentile(array, 2.5)),
        "high": float(np.percentile(array, 97.5)),
    }


def _confusion(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    return np.asarray(
        [
            ((y_true == 1) & (y_pred == 1)).sum(),
            ((y_true == 0) & (y_pred == 0)).sum(),
            ((y_true == 0) & (y_pred == 1)).sum(),
            ((y_true == 1) & (y_pred == 0)).sum(),
        ],
        dtype=np.int64,
    )


def _acc_f1_from_confusion(counts):
    tp, tn, fp, fn = (int(value) for value in counts)
    accuracy = (tp + tn) / max(1, tp + tn + fp + fn)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2.0 * precision * recall / max(1e-15, precision + recall)
    return accuracy, f1


def clustered_classification_bootstrap(
    conjectures, y_true, y_pred, replicates=2000, seed=42
):
    if replicates <= 0:
        raise ValueError("bootstrap replicates must be positive")
    grouped_indices = defaultdict(list)
    for index, conjecture in enumerate(conjectures):
        grouped_indices[str(conjecture)].append(index)
    names = sorted(grouped_indices)
    cluster_confusions = np.asarray(
        [
            _confusion(
                [y_true[index] for index in grouped_indices[name]],
                [y_pred[index] for index in grouped_indices[name]],
            )
            for name in names
        ]
    )
    rng = np.random.default_rng(seed)
    accuracies = []
    f1_values = []
    for _ in range(replicates):
        sampled = rng.integers(0, len(names), size=len(names))
        counts = cluster_confusions[sampled].sum(axis=0)
        accuracy, f1 = _acc_f1_from_confusion(counts)
        accuracies.append(accuracy)
        f1_values.append(f1)
    return {
        "unit": "conjecture",
        "replicates": int(replicates),
        "seed": int(seed),
        "cluster_count": len(names),
        "acc": _percentile_interval(accuracies),
        "f1": _percentile_interval(f1_values),
    }


def query_ranking_metrics(ordered_relevance, relevant_total, k_values):
    relevant_total = int(relevant_total)
    if relevant_total <= 0:
        return None
    relevance = [int(value) for value in ordered_relevance]
    hit_positions = [index + 1 for index, value in enumerate(relevance) if value]
    reciprocal_rank = 1.0 / hit_positions[0] if hit_positions else 0.0
    running_hits = 0
    precision_sum = 0.0
    for index, value in enumerate(relevance, start=1):
        if value:
            running_hits += 1
            precision_sum += running_hits / index
    average_precision = precision_sum / relevant_total
    by_k = {}
    for k in k_values:
        prefix = relevance[:k]
        hits = sum(prefix)
        dcg = sum(
            value / math.log2(index + 2)
            for index, value in enumerate(prefix)
        )
        ideal_hits = min(relevant_total, k)
        idcg = sum(1.0 / math.log2(index + 2) for index in range(ideal_hits))
        by_k[str(k)] = {
            "recall": hits / relevant_total,
            "hit": float(hits > 0),
            "ndcg": dcg / idcg if idcg else 0.0,
        }
    return {
        "reciprocal_rank": reciprocal_rank,
        "average_precision": average_precision,
        "by_k": by_k,
    }


def aggregate_query_metrics(query_metrics, k_values, depth):
    valid = [item for item in query_metrics if item is not None]
    if not valid:
        raise RuntimeError("ranking metrics require at least one query with positives")
    return {
        "evaluated_query_count": len(valid),
        "mrr_at_depth": float(
            np.mean([item["reciprocal_rank"] for item in valid])
        ),
        "map_at_depth": float(
            np.mean([item["average_precision"] for item in valid])
        ),
        "depth": int(depth),
        "by_k": {
            str(k): {
                "macro_recall": float(
                    np.mean([item["by_k"][str(k)]["recall"] for item in valid])
                ),
                "query_hit_rate": float(
                    np.mean([item["by_k"][str(k)]["hit"] for item in valid])
                ),
                "macro_ndcg": float(
                    np.mean([item["by_k"][str(k)]["ndcg"] for item in valid])
                ),
            }
            for k in k_values
        },
    }


def bootstrap_query_metrics(query_metrics, k_values, replicates=2000, seed=42):
    valid = [item for item in query_metrics if item is not None]
    rng = np.random.default_rng(seed)
    values = {"mrr_at_depth": [], "map_at_depth": []}
    for k in k_values:
        for name in ("macro_recall", "query_hit_rate", "macro_ndcg"):
            values[f"{name}@{k}"] = []
    for _ in range(replicates):
        indices = rng.integers(0, len(valid), size=len(valid))
        sampled = [valid[index] for index in indices]
        values["mrr_at_depth"].append(
            np.mean([item["reciprocal_rank"] for item in sampled])
        )
        values["map_at_depth"].append(
            np.mean([item["average_precision"] for item in sampled])
        )
        for k in k_values:
            for source, target in (
                ("recall", "macro_recall"),
                ("hit", "query_hit_rate"),
                ("ndcg", "macro_ndcg"),
            ):
                values[f"{target}@{k}"].append(
                    np.mean([item["by_k"][str(k)][source] for item in sampled])
                )
    return {
        "unit": "conjecture",
        "replicates": int(replicates),
        "seed": int(seed),
        "query_count": len(valid),
        "ci95": {name: _percentile_interval(items) for name, items in values.items()},
    }


def _sampled_pair_ranking(conjectures, premises, labels, scores, k_values):
    grouped = defaultdict(list)
    for conjecture, premise, label, score in zip(
        conjectures, premises, labels, scores
    ):
        grouped[str(conjecture)].append((str(premise), int(label), float(score)))
    query_metrics = []
    no_positive = []
    for conjecture in sorted(grouped):
        rows = sorted(grouped[conjecture], key=lambda item: (-item[2], item[0]))
        relevant_total = sum(item[1] for item in rows)
        current = query_ranking_metrics(
            [item[1] for item in rows], relevant_total, k_values
        )
        if current is None:
            no_positive.append(conjecture)
        query_metrics.append(current)
    depth = max(len(rows) for rows in grouped.values())
    return query_metrics, {
        "scope": "ranking among labeled positive and sampled-negative pairs",
        "query_count": len(grouped),
        "queries_without_positive": no_positive,
        **aggregate_query_metrics(query_metrics, k_values, depth),
    }


def _full_candidate_ranking(
    conjectures, premises, labels, rankings, k_values
):
    relevant = defaultdict(set)
    all_queries = set()
    for conjecture, premise, label in zip(conjectures, premises, labels):
        conjecture = str(conjecture)
        all_queries.add(conjecture)
        if int(label) == 1:
            relevant[conjecture].add(str(premise))
    missing = sorted(all_queries - set(rankings))
    if missing:
        raise RuntimeError(f"rankings are missing {len(missing)} test conjectures")
    query_metrics = []
    no_positive = []
    duplicate_rankings = []
    for conjecture in sorted(all_queries):
        ordered = [str(item) for item in rankings[conjecture]]
        if len(ordered) != len(set(ordered)):
            duplicate_rankings.append(conjecture)
        relevant_names = relevant[conjecture]
        current = query_ranking_metrics(
            [int(name in relevant_names) for name in ordered],
            len(relevant_names),
            k_values,
        )
        if current is None:
            no_positive.append(conjecture)
        query_metrics.append(current)
    if duplicate_rankings:
        raise RuntimeError(
            f"duplicate premises in rankings for {duplicate_rankings[:5]}"
        )
    depth = max(len(rankings[name]) for name in all_queries)
    return query_metrics, {
        "scope": "full chainy candidate ranking truncated at exported depth",
        "query_count": len(all_queries),
        "queries_without_positive": no_positive,
        "relevant_premise_count": sum(len(values) for values in relevant.values()),
        **aggregate_query_metrics(query_metrics, k_values, depth),
    }


def evaluate(
    data_root,
    predictions_path,
    output_json,
    rankings_path=None,
    k_values=(1, 5, 10, 20, 32, 64, 128, 256, 512, 1024),
    bootstrap_replicates=2000,
    bootstrap_seed=42,
):
    predictions_path = Path(predictions_path)
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    test_path = Path(resolve_split_file(str(data_root), "test"))
    pairs = load_pairs(test_path)
    n = len(pairs)
    required = ("y_true", "y_pred", "positive_score")
    if any(len(predictions.get(name, [])) != n for name in required):
        raise RuntimeError("prediction arrays do not match the raw test pair count")
    conjectures = [str(item[0]) for item in pairs]
    premises = [str(item[1]) for item in pairs]
    labels = [int(item[2]) for item in pairs]
    y_true = [int(item) for item in predictions["y_true"]]
    y_pred = [int(item) for item in predictions["y_pred"]]
    scores = [float(item) for item in predictions["positive_score"]]
    if labels != y_true:
        raise RuntimeError("prediction labels/order do not match the raw test split")
    if "conjecture" in predictions and predictions["conjecture"] != conjectures:
        raise RuntimeError("prediction conjecture IDs do not match the raw test split")
    if "premise" in predictions and predictions["premise"] != premises:
        raise RuntimeError("prediction premise IDs do not match the raw test split")

    classification = binary_metrics(y_true, y_pred, scores)
    classification_ci = clustered_classification_bootstrap(
        conjectures,
        y_true,
        y_pred,
        replicates=bootstrap_replicates,
        seed=bootstrap_seed,
    )
    sampled_queries, sampled_summary = _sampled_pair_ranking(
        conjectures, premises, labels, scores, k_values
    )
    sampled_ci = bootstrap_query_metrics(
        sampled_queries,
        k_values,
        replicates=bootstrap_replicates,
        seed=bootstrap_seed,
    )
    payload = {
        "protocol": "conjecture-disjoint fixed-seed held-out evaluation",
        "claim_boundary": (
            "Bootstrap intervals condition on the trained checkpoint and quantify "
            "variation across held-out conjectures, not retraining-seed uncertainty."
        ),
        "test_split_sha256": sha256_file(test_path),
        "predictions_sha256": sha256_file(predictions_path),
        "classification": classification,
        "classification_cluster_bootstrap": classification_ci,
        "sampled_pair_ranking": sampled_summary,
        "sampled_pair_ranking_cluster_bootstrap": sampled_ci,
        "full_candidate_ranking": None,
        "full_candidate_ranking_cluster_bootstrap": None,
    }
    if rankings_path:
        rankings_path = Path(rankings_path)
        rankings = json.loads(rankings_path.read_text(encoding="utf-8"))
        full_queries, full_summary = _full_candidate_ranking(
            conjectures, premises, labels, rankings, k_values
        )
        payload["rankings_sha256"] = sha256_file(rankings_path)
        payload["full_candidate_ranking"] = full_summary
        payload["full_candidate_ranking_cluster_bootstrap"] = bootstrap_query_metrics(
            full_queries,
            k_values,
            replicates=bootstrap_replicates,
            seed=bootstrap_seed,
        )
    atomic_write_json(payload, output_json)
    return payload


def _write_csv(payload, path):
    rows = []
    classification = payload["classification"]
    ci = payload["classification_cluster_bootstrap"]
    for metric in ("acc", "f1", "precision", "recall", "auroc", "auprc"):
        interval = ci.get(metric, {})
        rows.append(
            {
                "scope": "classification",
                "metric": metric,
                "value": classification[metric],
                "ci95_low": interval.get("low", ""),
                "ci95_high": interval.get("high", ""),
            }
        )
    for scope in ("sampled_pair_ranking", "full_candidate_ranking"):
        summary = payload.get(scope)
        if summary is None:
            continue
        ci_payload = payload[f"{scope}_cluster_bootstrap"]["ci95"]
        rows.append(
            {
                "scope": scope,
                "metric": f"MRR@{summary['depth']}",
                "value": summary["mrr_at_depth"],
                "ci95_low": ci_payload["mrr_at_depth"]["low"],
                "ci95_high": ci_payload["mrr_at_depth"]["high"],
            }
        )
        for k, item in summary["by_k"].items():
            for key, label in (
                ("macro_recall", "Recall"),
                ("query_hit_rate", "HitRate"),
                ("macro_ndcg", "NDCG"),
            ):
                interval = ci_payload[f"{key}@{k}"]
                rows.append(
                    {
                        "scope": scope,
                        "metric": f"{label}@{k}",
                        "value": item[key],
                        "ci95_low": interval["low"],
                        "ci95_high": interval["high"],
                    }
                )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("scope", "metric", "value", "ci95_low", "ci95_high"),
        )
        writer.writeheader()
        writer.writerows(rows)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate classification and ranking on held-out conjectures."
    )
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--rankings", default="")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument(
        "--k-values",
        nargs="+",
        type=int,
        default=[1, 5, 10, 20, 32, 64, 128, 256, 512, 1024],
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    return parser


def main():
    args = build_parser().parse_args()
    k_values = tuple(sorted(set(args.k_values)))
    if not k_values or any(k <= 0 for k in k_values):
        raise ValueError("K values must be positive")
    payload = evaluate(
        data_root=args.data_root,
        predictions_path=args.predictions,
        output_json=args.output_json,
        rankings_path=args.rankings or None,
        k_values=k_values,
        bootstrap_replicates=args.bootstrap_replicates,
        bootstrap_seed=args.bootstrap_seed,
    )
    _write_csv(payload, args.output_csv)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
