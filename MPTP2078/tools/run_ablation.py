import argparse
import csv
import json
import shlex
import subprocess
import sys
from pathlib import Path

from lpwl_v72.metrics import mean_sd_t95

from tools.paired_significance import compare_prediction_roots


CONFIG_KEYS = (
    "hidden",
    "layers",
    "lr",
    "weight_decay",
    "lr_step",
    "lr_gamma",
    "dropout",
    "type_dim",
    "n_rules",
)
DEFAULT_MODES = (
    "full",
    "no_cross_attention",
    "no_edge_type",
    "no_structured_alignment",
    "no_literal_pool",
    "proof_witness_only",
    "similarity_only",
)
METRICS = ("acc", "f1", "precision", "recall", "auroc", "auprc")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def parse_ints(text):
    values = [int(value) for value in text.replace(",", " ").split()]
    if len(values) < 2 or len(values) != len(set(values)):
        raise ValueError("ablation requires at least two unique seeds")
    return values


def resolve_config(path):
    if not path:
        return {
            "hidden": 256,
            "layers": 3,
            "lr": 0.001,
            "weight_decay": 0.0001,
            "lr_step": 50,
            "lr_gamma": 0.5,
            "dropout": 0.1,
            "type_dim": 16,
            "n_rules": 8,
        }
    payload = load_json(path)
    config = payload.get("config", payload)
    missing = [key for key in CONFIG_KEYS if key not in config]
    if missing:
        raise ValueError(f"ablation config is missing: {missing}")
    return {key: config[key] for key in CONFIG_KEYS}


def run_one(args, mode, seed, config):
    mode_root = Path(args.output_root) / mode
    run_dir = mode_root / f"seed_{seed}"
    summary_path = run_dir / "summary.json"
    expected = {"seed": seed, "epochs": args.epochs, "ablation": mode}
    if summary_path.is_file():
        summary = load_json(summary_path)
        run_args = summary.get("args", {})
        if (
            summary.get("test_evaluations") == 1
            and summary.get("validation_only") is False
            and all(run_args.get(key) == value for key, value in expected.items())
            and all(run_args.get(key) == config[key] for key in CONFIG_KEYS)
        ):
            print(f"[resume] ablation={mode} seed={seed}", flush=True)
            return summary
        raise RuntimeError(f"mismatched existing ablation run: {summary_path}")

    command = [
        sys.executable,
        "-m",
        "lpwl_v72.main",
        "--data_root",
        args.data_root,
        "--protocol",
        args.protocol,
        "--results_dir",
        str(mode_root),
        "--epochs",
        str(args.epochs),
        "--batch_size",
        str(args.batch_size),
        "--num_workers",
        str(args.num_workers),
        "--seed",
        str(seed),
        "--device",
        args.device,
        "--ablation",
        mode,
        "--tag",
        f"ablation_{mode}_seed{seed}",
    ]
    for key in CONFIG_KEYS:
        command.extend(["--" + key, str(config[key])])
    if args.provenance_manifest:
        command.extend(["--provenance_manifest", args.provenance_manifest])
    if args.protocol == "atwgnns_mptp":
        command.append("--require_atwgnns_provenance")
    print("[cmd] " + " ".join(shlex.quote(part) for part in command), flush=True)
    subprocess.run(command, check=True)
    summary = load_json(summary_path)
    if summary.get("test_evaluations") != 1:
        raise RuntimeError(f"ablation did not produce one test evaluation: {summary_path}")
    return summary


def load_full_run(root, seed, config, epochs):
    summary_path = Path(root) / f"seed_{seed}" / "summary.json"
    predictions_path = summary_path.parent / "test_predictions.json"
    if not summary_path.is_file() or not predictions_path.is_file():
        raise FileNotFoundError(
            f"formal full-model result is missing for seed {seed}: {summary_path}"
        )
    summary = load_json(summary_path)
    run_args = summary.get("args", {})
    if summary.get("test_evaluations") != 1 or summary.get("final_test") is None:
        raise RuntimeError(f"invalid full-model result: {summary_path}")
    if run_args.get("epochs") != epochs:
        raise RuntimeError(f"full-model epoch budget differs in {summary_path}")
    if run_args.get("ablation", "full") != "full":
        raise RuntimeError(f"full-model result is an ablation: {summary_path}")
    if any(run_args.get(key) != config[key] for key in CONFIG_KEYS):
        raise RuntimeError(f"full-model hyperparameters differ in {summary_path}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run MPTP2078 LPWL ablations.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument(
        "--full-results-root",
        default="",
        help="reuse formal full-model runs instead of evaluating them again",
    )
    parser.add_argument("--config-json", default="")
    parser.add_argument("--protocol", default="legacy_v72")
    parser.add_argument("--provenance-manifest", default="")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seeds", default="0 1 42")
    parser.add_argument("--modes", default=" ".join(DEFAULT_MODES))
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--permutation-samples", type=int, default=5000)
    args = parser.parse_args()
    seeds = parse_ints(args.seeds)
    modes = args.modes.replace(",", " ").split()
    if "full" not in modes:
        raise ValueError("ablation modes must include full")
    if len(set(modes)) != len(modes):
        raise ValueError("ablation modes must be unique")
    config = resolve_config(args.config_json)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    summaries = {}
    for mode in modes:
        if mode == "full" and args.full_results_root:
            summaries[mode] = [
                load_full_run(args.full_results_root, seed, config, args.epochs)
                for seed in seeds
            ]
            print(
                f"[reuse] full-model predictions from {args.full_results_root}",
                flush=True,
            )
        else:
            summaries[mode] = [run_one(args, mode, seed, config) for seed in seeds]

    table = []
    for mode in modes:
        row = {"mode": mode}
        for metric in METRICS:
            values = [item["final_test"][metric] for item in summaries[mode]]
            row[metric] = mean_sd_t95(values)
        table.append(row)

    payload = {
        "schema_version": 1,
        "protocol": args.protocol,
        "seeds": seeds,
        "epochs": args.epochs,
        "config": config,
        "modes": modes,
        "metrics": table,
        "component_interpretation": {
            "no_cross_attention": "replace cross-attention pooling with global mean pooling",
            "no_edge_type": "remove intra-formula edge-type embeddings while retaining graph structure",
            "no_node_rule": "remove node-symbol rule bias",
            "no_rule_weight": "remove learnable graph-level rule weighting",
            "no_structured_alignment": "remove typed cross-formula message passing while retaining pooling and attention",
            "no_literal_pool": "zero the literal-witness pooled vectors while retaining alignment and attention",
            "proof_witness_only": "retain only unifiable/complementary cross-formula relations",
            "similarity_only": "retain only exact/predicate/functor/scope relations",
            "no_cross_graph": "remove all cross-formula relations",
        },
        "claim_boundary": (
            "Ablations use the same data split, seeds, optimizer configuration and "
            "single final test evaluation per run. They measure component contribution, "
            "not independent new methods."
        ),
    }
    (output_root / "ablation_summary.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (output_root / "ablation_table.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        fields = ["mode", *METRICS]
        writer = csv.writer(handle)
        writer.writerow(fields)
        for row in table:
            writer.writerow(
                [
                    row["mode"],
                    *[
                        f"{row[metric]['mean']:.6f} +/- {row[metric]['sample_sd']:.6f}"
                        for metric in METRICS
                    ],
                ]
            )
    lines = [
        "# MPTP2078 Ablation Results",
        "",
        "Values are mean +/- sample SD with two-sided 95% t intervals over the listed seeds.",
        "",
        "| Variant | ACC | F1 | Precision | Recall | AUROC | AUPRC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table:
        cells = []
        for metric in METRICS:
            item = row[metric]
            cells.append(
                f"{item['mean']:.4f} +/- {item['sample_sd']:.4f} "
                f"[{item['ci95_low']:.4f}, {item['ci95_high']:.4f}]"
            )
        lines.append(f"| {row['mode']} | " + " | ".join(cells) + " |")
    (output_root / "ablation_table.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    full_root = (
        Path(args.full_results_root)
        if args.full_results_root
        else output_root / "full"
    )
    paired_dir = output_root / "paired_vs_full"
    paired_dir.mkdir(parents=True, exist_ok=True)
    for mode in modes:
        if mode == "full":
            continue
        comparison = compare_prediction_roots(
            output_root / mode,
            full_root,
            seeds=seeds,
            bootstrap_samples=args.bootstrap_samples,
            permutation_samples=args.permutation_samples,
            seed=42,
        )
        (paired_dir / f"{mode}.json").write_text(
            json.dumps(comparison, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    print(f"[done] ablation outputs are under {output_root}", flush=True)


if __name__ == "__main__":
    main()
