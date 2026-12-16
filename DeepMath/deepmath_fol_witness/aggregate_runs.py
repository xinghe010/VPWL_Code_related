import argparse
import hashlib
import json
import math
import statistics


T_975 = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}


def _load(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _summary(values):
    mean = statistics.mean(values)
    if len(values) < 2:
        return {"mean": mean, "std": 0.0, "ci95": [mean, mean], "n": 1}
    std = statistics.stdev(values)
    critical = T_975.get(len(values) - 1, 1.96)
    half = critical * std / math.sqrt(len(values))
    return {
        "mean": mean,
        "std": std,
        "ci95": [mean - half, mean + half],
        "n": len(values),
        "ci_method": "two-sided Student-t over random seeds",
    }


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate DeepMath model summaries over random seeds."
    )
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--expected_runs", type=int, default=0)
    parser.add_argument("--protocol_manifest", default="")
    args = parser.parse_args()
    runs = [_load(path) for path in args.inputs]
    if args.expected_runs and len(runs) != args.expected_runs:
        raise ValueError(
            f"expected {args.expected_runs} runs, received {len(runs)}"
        )
    seeds = [int(run["args"]["seed"]) for run in runs]
    if len(seeds) != len(set(seeds)):
        raise ValueError(f"duplicate random seeds in aggregate: {seeds}")
    if any(int(run.get("test_evaluations", 1)) != 1 for run in runs):
        raise ValueError("every run must evaluate the test split exactly once")

    def _single(values, label):
        unique = set(values)
        if len(unique) != 1:
            raise ValueError(f"runs disagree on {label}: {sorted(unique)}")
        return values[0]

    test_hash = _single(
        [run.get("test_split", {}).get("sha256", "") for run in runs],
        "test split SHA-256",
    )
    if not test_hash:
        raise ValueError("run summaries are missing the test split SHA-256")
    protocol_hash = _single(
        [
            run.get("protocol_manifest", {}).get("sha256", "")
            for run in runs
        ],
        "protocol manifest SHA-256",
    )
    if not protocol_hash:
        raise ValueError("run summaries are missing the protocol manifest hash")
    if args.protocol_manifest:
        current_protocol_hash = _sha256(args.protocol_manifest)
        if protocol_hash != current_protocol_hash:
            raise ValueError(
                "run summaries were produced under a different protocol or "
                "source-code audit; retrain instead of mixing stale runs"
            )
    _single(
        [run.get("selection_metric") for run in runs],
        "checkpoint selection metric",
    )
    ignored_args = {"seed", "tag", "results_dir", "device"}
    required_hyperparameters = (
        "epochs",
        "batch_size",
        "hidden",
        "layers",
        "lr",
        "weight_decay",
        "dropout",
        "witness_backend",
        "task",
        "ranking_weight",
        "selection_metric",
    )
    shared_keys = [
        key
        for key in required_hyperparameters
        if all(key in run["args"] for run in runs)
    ]
    canonical_args = [
        json.dumps(
            {
                key: run["args"][key]
                for key in shared_keys
                if key not in ignored_args
            },
            sort_keys=True,
        )
        for run in runs
    ]
    _single(canonical_args, "non-seed hyperparameters")
    metric_paths = {
        "acc": ("final_test", "acc"),
        "precision": ("final_test", "precision"),
        "recall": ("final_test", "recall"),
        "specificity": ("final_test", "specificity"),
        "f1": ("final_test", "f1"),
        "balanced_acc": ("final_test", "balanced_acc"),
        "mcc": ("final_test", "mcc"),
        "auc_roc": ("final_test", "auc_roc"),
        "average_precision": ("final_test", "average_precision"),
        "mrr": ("ranking", "mrr"),
        "ndcg": ("ranking", "ndcg"),
        "recall@32": ("ranking", "recall@32"),
        "recall@64": ("ranking", "recall@64"),
        "recall@128": ("ranking", "recall@128"),
        "recall@256": ("ranking", "recall@256"),
        "recall@512": ("ranking", "recall@512"),
        "recall@1024": ("ranking", "recall@1024"),
    }
    metrics = {}
    for name, path in metric_paths.items():
        values = [
            run[path[0]][path[1]]
            for run in runs
            if path[1] in run.get(path[0], {})
        ]
        if values:
            metrics[name] = _summary(values)
    output = {
        "runs": args.inputs,
        "seeds": seeds,
        "metrics": metrics,
        "provenance": {
            "test_split_sha256": test_hash,
            "protocol_manifest_sha256": protocol_hash,
            "protocol_manifest_path": args.protocol_manifest or None,
            "test_evaluations_per_run": 1,
            "non_seed_hyperparameters_identical": True,
        },
    }
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
