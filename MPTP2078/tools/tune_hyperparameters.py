import argparse
import csv
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from lpwl_v72.metrics import mean_sd_t95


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


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _parse_seeds(text):
    seeds = [int(value) for value in text.replace(",", " ").split()]
    if len(seeds) < 2 or len(seeds) != len(set(seeds)):
        raise ValueError("confirmation requires at least two unique seeds")
    return seeds


def _validate_grid(payload):
    if not isinstance(payload, list) or not payload:
        raise ValueError("tuning grid must be a non-empty JSON list")
    seen = set()
    for config in payload:
        missing = [key for key in ("id", *CONFIG_KEYS) if key not in config]
        extra = sorted(set(config) - {"id", *CONFIG_KEYS})
        if missing or extra:
            raise ValueError(
                f"invalid config keys for {config.get('id')}: "
                f"missing={missing} extra={extra}"
            )
        config_id = str(config["id"])
        if not config_id.replace("_", "").isalnum() or config_id in seen:
            raise ValueError(f"invalid or duplicate config id: {config_id}")
        seen.add(config_id)
        if config["hidden"] <= 0 or config["layers"] <= 0:
            raise ValueError(f"non-positive architecture size in {config_id}")
        if config["lr"] <= 0 or config["weight_decay"] < 0:
            raise ValueError(f"invalid optimizer value in {config_id}")
        if not 0 <= config["dropout"] < 1:
            raise ValueError(f"invalid dropout in {config_id}")
    return payload


def _command(args, config, seed, epochs, results_dir, phase):
    command = [
        sys.executable,
        "-m",
        "lpwl_v72.main",
        "--data_root",
        args.data_root,
        "--protocol",
        args.protocol,
        "--results_dir",
        str(results_dir),
        "--epochs",
        str(epochs),
        "--batch_size",
        str(args.batch_size),
        "--num_workers",
        str(args.num_workers),
        "--seed",
        str(seed),
        "--device",
        args.device,
        "--validation_only",
        "--tag",
        f"binary_tuning_{phase}_{config['id']}_seed{seed}",
    ]
    for key in CONFIG_KEYS:
        command.extend(["--" + key, str(config[key])])
    if args.provenance_manifest:
        command.extend(["--provenance_manifest", args.provenance_manifest])
    if args.protocol == "atwgnns_mptp":
        command.append("--require_atwgnns_provenance")
    return command


def _summary_matches(summary, config, seed, epochs, args):
    run_args = summary.get("args", {})
    expected = {
        "seed": seed,
        "epochs": epochs,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "protocol": args.protocol,
        **{key: config[key] for key in CONFIG_KEYS},
    }
    return (
        summary.get("validation_only") is True
        and summary.get("test_evaluations") == 0
        and summary.get("final_test") is None
        and all(run_args.get(key) == value for key, value in expected.items())
    )


def _run_config(args, config, seed, epochs, phase_dir, phase):
    results_dir = phase_dir / config["id"]
    run_dir = results_dir / f"seed_{seed}"
    summary_path = run_dir / "summary.json"
    predictions_path = run_dir / "test_predictions.json"
    if predictions_path.exists():
        raise RuntimeError(
            f"test predictions found in tuning directory: {predictions_path}"
        )
    if summary_path.is_file():
        summary = _load_json(summary_path)
        if not _summary_matches(summary, config, seed, epochs, args):
            raise RuntimeError(
                f"existing tuning run has mismatched settings: {summary_path}"
            )
        print(f"[resume] {phase} {config['id']} seed={seed}", flush=True)
        return summary
    command = _command(args, config, seed, epochs, results_dir, phase)
    print("[cmd] " + " ".join(shlex.quote(part) for part in command), flush=True)
    subprocess.run(command, check=True)
    summary = _load_json(summary_path)
    if not _summary_matches(summary, config, seed, epochs, args):
        raise RuntimeError(f"invalid validation-only summary: {summary_path}")
    if predictions_path.exists():
        raise RuntimeError("validation-only run unexpectedly evaluated the test set")
    return summary


def _write_outputs(root, grid, coarse_rows, confirm_rows, selected, best, args):
    stats = []
    for config in selected:
        values = [
            row["best_validation_acc"]
            for row in confirm_rows
            if row["config_id"] == config["id"]
        ]
        item = {"config_id": config["id"], **mean_sd_t95(values)}
        stats.append(item)
    stats.sort(key=lambda item: (-item["mean"], item["sample_sd"], item["config_id"]))
    manifest_material = {
        "grid": grid,
        "coarse_seed": args.coarse_seed,
        "confirm_seeds": args.confirm_seeds,
        "coarse_epochs": args.coarse_epochs,
        "confirm_epochs": args.confirm_epochs,
        "selection_metric": "mean validation accuracy",
    }
    payload = {
        "schema_version": 1,
        "test_evaluations_during_tuning": 0,
        "selection_metric": "mean validation accuracy over confirmation seeds",
        "coarse": coarse_rows,
        "selected_for_confirmation": [item["id"] for item in selected],
        "confirmation": confirm_rows,
        "confirmation_statistics": stats,
        "best_config": best,
        "tuning_manifest_sha256": hashlib.sha256(
            json.dumps(manifest_material, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "claim_boundary": (
            "Test hashes and counts were audited for protocol integrity, but no test "
            "graphs or model predictions were constructed during tuning. The selected "
            "configuration must be retrained with five final seeds before reporting."
        ),
    }
    _write_json(payload, root / "tuning_summary.json")
    _write_json(
        {
            "config": best,
            "selection_metric": payload["selection_metric"],
            "test_evaluations_during_tuning": 0,
            "tuning_manifest_sha256": payload["tuning_manifest_sha256"],
        },
        root / "best_config.json",
    )
    env_names = {
        "hidden": "HIDDEN",
        "layers": "LAYERS",
        "lr": "LR",
        "weight_decay": "WEIGHT_DECAY",
        "lr_step": "LR_STEP",
        "lr_gamma": "LR_GAMMA",
        "dropout": "DROPOUT",
        "type_dim": "TYPE_DIM",
        "n_rules": "N_RULES",
    }
    env_lines = [
        "# Generated from validation-only tuning. Do not edit.",
        *[f"export {env_names[key]}={best[key]}" for key in CONFIG_KEYS],
        f"export RUN_TAG_PREFIX=lpwl_v72_tuned_{best['id']}",
    ]
    (root / "best_config.env").write_text(
        "\n".join(env_lines) + "\n", encoding="utf-8"
    )
    with (root / "tuning_table.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "config_id",
                "mean",
                "sample_sd",
                "ci95_low",
                "ci95_high",
                "n",
            ),
        )
        writer.writeheader()
        writer.writerows({key: item[key] for key in writer.fieldnames} for item in stats)
    lines = [
        "# Binary Hyperparameter Selection",
        "",
        "Test provenance was audited, but no test graphs or model predictions were constructed during tuning.",
        "",
        "| Config | Mean validation ACC | SD | 95% t-CI |",
        "|---|---:|---:|---:|",
    ]
    for item in stats:
        lines.append(
            f"| {item['config_id']} | {item['mean']:.6f} | "
            f"{item['sample_sd']:.6f} | "
            f"[{item['ci95_low']:.6f}, {item['ci95_high']:.6f}] |"
        )
    lines.extend(["", f"Selected config: `{best['id']}`.", ""])
    (root / "tuning_table.md").write_text("\n".join(lines), encoding="utf-8")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Two-stage validation-only tuning for frozen V7-2 LPWL."
    )
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--grid", required=True)
    parser.add_argument(
        "--protocol",
        choices=("legacy_v72", "atwgnns_mptp", "custom"),
        default="legacy_v72",
    )
    parser.add_argument("--provenance-manifest", default="")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--coarse-seed", type=int, default=314159)
    parser.add_argument("--confirm-seeds", default="271828 161803 104729")
    parser.add_argument("--coarse-epochs", type=int, default=60)
    parser.add_argument("--confirm-epochs", type=int, default=120)
    parser.add_argument("--top-k", type=int, default=2)
    return parser


def main():
    args = build_parser().parse_args()
    args.confirm_seeds = _parse_seeds(args.confirm_seeds)
    if args.top_k <= 0 or args.coarse_epochs <= 0 or args.confirm_epochs <= 0:
        raise ValueError("top-k and epoch budgets must be positive")
    grid = _validate_grid(_load_json(args.grid))
    if args.top_k > len(grid):
        raise ValueError("top-k exceeds the number of grid configurations")
    root = Path(args.output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)

    coarse_rows = []
    for config in grid:
        summary = _run_config(
            args,
            config,
            args.coarse_seed,
            args.coarse_epochs,
            root / "coarse",
            "coarse",
        )
        coarse_rows.append(
            {
                "config_id": config["id"],
                "seed": args.coarse_seed,
                "best_validation_acc": summary["best_validation_acc"],
                "best_epoch_zero_based": summary["best_epoch_zero_based"],
            }
        )
    coarse_rows.sort(
        key=lambda item: (-item["best_validation_acc"], item["config_id"])
    )
    config_by_id = {item["id"]: item for item in grid}
    selected = [config_by_id[item["config_id"]] for item in coarse_rows[: args.top_k]]

    confirm_rows = []
    for config in selected:
        for seed in args.confirm_seeds:
            summary = _run_config(
                args,
                config,
                seed,
                args.confirm_epochs,
                root / "confirmation",
                "confirmation",
            )
            confirm_rows.append(
                {
                    "config_id": config["id"],
                    "seed": seed,
                    "best_validation_acc": summary["best_validation_acc"],
                    "best_epoch_zero_based": summary["best_epoch_zero_based"],
                }
            )
    ranked = []
    for config in selected:
        values = [
            row["best_validation_acc"]
            for row in confirm_rows
            if row["config_id"] == config["id"]
        ]
        ranked.append((sum(values) / len(values), config["id"]))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    best = config_by_id[ranked[0][1]]
    _write_outputs(root, grid, coarse_rows, confirm_rows, selected, best, args)
    print(
        f"[tuning done] selected={best['id']} mean_valid={ranked[0][0]:.6f} "
        f"config={root / 'best_config.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
