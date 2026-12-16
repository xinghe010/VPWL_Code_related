import argparse
import csv
import json
import os

from lpwl_v72.metrics import METRIC_NAMES, mean_sd_t95


PUBLISHED_ATWGNNS = {
    "TW-GNN (reported)": {
        "acc": 0.8812,
        "recall": 0.8695,
        "precision": 0.8815,
        "f1": 0.8804,
    },
    "ATWGNNS (reported)": {
        "acc": 0.8861,
        "recall": 0.8773,
        "precision": 0.8919,
        "f1": 0.8845,
    },
}


def load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(payload, path):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)


def parse_seeds(text):
    return [int(value.strip()) for value in text.split(",") if value.strip()]


def assert_same_protocol(runs):
    reference = runs[0]
    keys = (
        "protocol_profile",
        "comparability",
        "frozen_method_sha256",
    )
    for run in runs[1:]:
        for key in keys:
            if run[key] != reference[key]:
                raise RuntimeError(f"runs disagree on {key}")
    ignored_args = {"seed", "results_dir", "tag", "device"}
    reference_args = {
        key: value for key, value in reference["args"].items()
        if key not in ignored_args
    }
    for run in runs[1:]:
        current_args = {
            key: value for key, value in run["args"].items()
            if key not in ignored_args
        }
        if current_args != reference_args:
            raise RuntimeError("runs use different non-seed hyperparameters")


def format_percent(stat):
    return (
        f"{100 * stat['mean']:.2f} +/- {100 * stat['sample_sd']:.2f} "
        f"[{100 * stat['ci95_low']:.2f}, {100 * stat['ci95_high']:.2f}]"
    )


def write_markdown(path, aggregate, runs):
    stats = aggregate["metrics"]
    strict = aggregate["strict_atwgnns_comparable"]
    protocol_label = (
        "same release protocol"
        if strict
        else "historical V7-2 split; external reference only"
    )
    lines = [
        "# MPTP2078 Binary Classification Results",
        "",
        "Values for LPWL are mean +/- sample SD [95% t-CI] over five independent seeds.",
        "",
        "| Method | Protocol | ACC (%) | Recall (%) | Precision (%) | F1 (%) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for method, values in PUBLISHED_ATWGNNS.items():
        lines.append(
            f"| {method} | ATWGNNS paper | {100 * values['acc']:.2f} | "
            f"{100 * values['recall']:.2f} | {100 * values['precision']:.2f} | "
            f"{100 * values['f1']:.2f} |"
        )
    lines.append(
        f"| LPWL (ours) | {protocol_label} | {format_percent(stats['acc'])} | "
        f"{format_percent(stats['recall'])} | {format_percent(stats['precision'])} | "
        f"{format_percent(stats['f1'])} |"
    )
    lines.extend([
        "",
        "| Method | Balanced ACC (%) | MCC (%) | AUROC (%) | AUPRC (%) |",
        "|---|---:|---:|---:|---:|",
        f"| LPWL (ours) | {format_percent(stats['balanced_acc'])} | "
        f"{format_percent(stats['mcc'])} | {format_percent(stats['auroc'])} | "
        f"{format_percent(stats['auprc'])} |",
        "",
        "## Per-Seed Appendix",
        "",
        "| Seed | Best validation epoch | ACC (%) | Precision (%) | Recall (%) | F1 (%) | AUROC (%) | AUPRC (%) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for run in runs:
        metrics = run["final_test"]
        lines.append(
            f"| {run['args']['seed']} | {run['best_epoch_zero_based'] + 1} | "
            f"{100 * metrics['acc']:.2f} | {100 * metrics['precision']:.2f} | "
            f"{100 * metrics['recall']:.2f} | {100 * metrics['f1']:.2f} | "
            f"{100 * metrics['auroc']:.2f} | {100 * metrics['auprc']:.2f} |"
        )
    lines.extend([
        "",
        "External TW-GNN/ATWGNNS values are copied from Table 2 of the supplied ATWGNNS paper.",
        "They are a strict direct comparison only when strict_atwgnns_comparable=true in aggregate.json.",
        "",
    ])
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--expected_seeds", default="0,1,42,123,2025")
    args = parser.parse_args()
    expected_seeds = parse_seeds(args.expected_seeds)
    if len(expected_seeds) != 5 or len(set(expected_seeds)) != 5:
        raise ValueError("AAAI primary report requires exactly five unique seeds")

    runs = []
    for seed in expected_seeds:
        path = os.path.join(args.results_dir, f"seed_{seed}", "summary.json")
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        run = load_json(path)
        if int(run["args"]["seed"]) != seed:
            raise RuntimeError(f"seed mismatch in {path}")
        if int(run.get("test_evaluations", 0)) != 1:
            raise RuntimeError(f"test was not evaluated exactly once in {path}")
        runs.append(run)
    assert_same_protocol(runs)

    metric_stats = {
        metric: mean_sd_t95([run["final_test"][metric] for run in runs])
        for metric in METRIC_NAMES
    }
    strict = all(
        run["comparability"] == "strict_atwgnns_same_data_protocol"
        for run in runs
    )
    aggregate = {
        "model": runs[0]["model"],
        "seeds": expected_seeds,
        "n_independent_runs": len(runs),
        "protocol_profile": runs[0]["protocol_profile"],
        "strict_atwgnns_comparable": strict,
        "interval": "two-sided 95% Student t interval across independent seeds",
        "metrics": metric_stats,
        "published_external_reference": PUBLISHED_ATWGNNS,
    }
    output_dir = os.path.join(args.results_dir, "aggregate")
    os.makedirs(output_dir, exist_ok=True)
    save_json(aggregate, os.path.join(output_dir, "aggregate.json"))

    with open(
        os.path.join(output_dir, "metrics_mean_sd_ci95.csv"),
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(("metric", "mean", "sample_sd", "ci95_low", "ci95_high", "n"))
        for metric in METRIC_NAMES:
            stat = metric_stats[metric]
            writer.writerow((
                metric,
                stat["mean"],
                stat["sample_sd"],
                stat["ci95_low"],
                stat["ci95_high"],
                stat["n"],
            ))

    with open(
        os.path.join(output_dir, "per_seed_metrics.csv"),
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(("seed", "best_epoch", *METRIC_NAMES))
        for run in runs:
            writer.writerow((
                run["args"]["seed"],
                run["best_epoch_zero_based"] + 1,
                *(run["final_test"][metric] for metric in METRIC_NAMES),
            ))

    write_markdown(
        os.path.join(output_dir, "paper_table.md"), aggregate, runs
    )
    print(f"[aggregate] wrote {output_dir}")
    for metric in ("acc", "precision", "recall", "f1", "mcc", "auroc", "auprc"):
        print(f"  {metric}: {format_percent(metric_stats[metric])}")
    print(f"  strict_atwgnns_comparable: {strict}")


if __name__ == "__main__":
    main()
