import argparse
import json
import os
import os.path as osp

from .fuse_rankings import fuse_record
from .provenance import sha256_file, stable_json_sha256, write_json_atomic


def _dcg(labels):
    import math

    return sum(
        (2**label - 1) / math.log2(index + 2)
        for index, label in enumerate(labels)
    )


def _metrics(records, primary_k):
    mrr_values = []
    recall_values = []
    ndcg_values = []
    for record in records:
        labels = [int(item.get("label", 0)) for item in record["items"]]
        positives = int(record.get("positive_count", sum(labels)))
        if positives <= 0:
            continue
        first = next(
            (index for index, label in enumerate(labels, start=1) if label),
            None,
        )
        mrr_values.append(0.0 if first is None else 1.0 / first)
        recall_values.append(sum(labels[:primary_k]) / positives)
        ideal = [1] * min(positives, len(labels))
        ideal.extend([0] * (len(labels) - len(ideal)))
        denominator = _dcg(ideal)
        ndcg_values.append(_dcg(labels) / denominator if denominator else 0.0)
    return {
        "mrr": sum(mrr_values) / max(1, len(mrr_values)),
        f"recall@{primary_k}": sum(recall_values) / max(1, len(recall_values)),
        "ndcg": sum(ndcg_values) / max(1, len(ndcg_values)),
        "problems": len(mrr_values),
    }


def _tuning_contract(validation_jsonl, alphas, metric, primary_k):
    source_dir = osp.dirname(__file__)
    return {
        "schema_version": 1,
        "stage": "validation_only_rank_fusion_tuning",
        "validation_rankings": {
            "path": osp.abspath(validation_jsonl),
            "sha256": sha256_file(validation_jsonl),
        },
        "alphas": [float(alpha) for alpha in alphas],
        "metric": metric,
        "primary_k": int(primary_k),
        "source_sha256": {
            "tune_fusion.py": sha256_file(__file__),
            "fuse_rankings.py": sha256_file(
                osp.join(source_dir, "fuse_rankings.py")
            ),
        },
        "tie_break": "highest_metric_then_lowest_alpha_lpwl",
    }


def main():
    parser = argparse.ArgumentParser(
        description="Tune BM25-LPWL fusion on the validation theorem split only."
    )
    parser.add_argument("--validation_jsonl", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--output_alpha", default="")
    parser.add_argument(
        "--alphas",
        nargs="+",
        type=float,
        default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    )
    parser.add_argument("--metric", choices=["mrr", "ndcg", "recall"], default="mrr")
    parser.add_argument("--primary_k", type=int, default=128)
    parser.add_argument("--reuse_if_valid", action="store_true")
    args = parser.parse_args()

    contract = _tuning_contract(
        args.validation_jsonl, args.alphas, args.metric, args.primary_k
    )
    contract_hash = stable_json_sha256(contract)
    if args.reuse_if_valid and osp.isfile(args.output_json):
        try:
            with open(args.output_json, "r", encoding="utf-8") as handle:
                existing = json.load(handle)
            alpha_valid = True
            if args.output_alpha:
                with open(args.output_alpha, "r", encoding="utf-8") as handle:
                    alpha_valid = abs(
                        float(handle.read().strip())
                        - float(existing["best_alpha_lpwl"])
                    ) <= 1e-12
            if (
                existing.get("tuning_contract") == contract
                and existing.get("tuning_contract_sha256") == contract_hash
                and alpha_valid
            ):
                print(f"[fusion-tuning-reuse] verified {args.output_json}")
                return
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            pass

    with open(args.validation_jsonl, "r", encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    rows = []
    for alpha in args.alphas:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("all alphas must be between 0 and 1")
        metrics = _metrics(
            [fuse_record(record, alpha) for record in records], args.primary_k
        )
        selection_key = (
            f"recall@{args.primary_k}" if args.metric == "recall" else args.metric
        )
        rows.append(
            {"alpha_lpwl": alpha, "selection_value": metrics[selection_key], **metrics}
        )
    best = max(rows, key=lambda row: (row["selection_value"], -row["alpha_lpwl"]))
    output = {
        "tuning_split": "validation",
        "test_labels_used": False,
        "fusion": "rank_normalized_linear_fusion",
        "selection_metric": (
            f"recall@{args.primary_k}" if args.metric == "recall" else args.metric
        ),
        "best_alpha_lpwl": best["alpha_lpwl"],
        "best": best,
        "grid": rows,
        "tuning_contract": contract,
        "tuning_contract_sha256": contract_hash,
    }
    write_json_atomic(output, args.output_json)
    if args.output_alpha:
        os.makedirs(osp.dirname(args.output_alpha) or ".", exist_ok=True)
        partial = args.output_alpha + ".tmp"
        with open(partial, "w", encoding="utf-8") as handle:
            handle.write(f"{best['alpha_lpwl']}\n")
        os.replace(partial, args.output_alpha)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
