import argparse
import csv
import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path


CONFIG_KEYS = (
    "feedback_lr",
    "feedback_weight_decay",
    "feedback_lr_step",
    "feedback_lr_gamma",
    "ranking_weight",
    "ranking_margin",
)
SUMMARY_KEYS = {
    "feedback_lr": "lr",
    "feedback_weight_decay": "weight_decay",
    "feedback_lr_step": "lr_step",
    "feedback_lr_gamma": "lr_gamma",
    "ranking_weight": "ranking_weight",
    "ranking_margin": "ranking_margin",
}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_seeds(text):
    values = [int(value) for value in text.replace(",", " ").split()]
    if not values or len(values) != len(set(values)):
        raise ValueError("tuning seeds must be unique")
    return values


def validate_grid(grid):
    if not isinstance(grid, list) or not grid:
        raise ValueError("E Prover tuning grid must be a non-empty list")
    ids = set()
    for config in grid:
        missing = [key for key in ("id", *CONFIG_KEYS) if key not in config]
        if missing:
            raise ValueError(f"config {config.get('id')} missing {missing}")
        if config["id"] in ids:
            raise ValueError(f"duplicate config id: {config['id']}")
        ids.add(config["id"])
        if config["feedback_lr"] <= 0 or config["feedback_weight_decay"] < 0:
            raise ValueError(f"invalid optimizer values in {config['id']}")
        if config["ranking_weight"] < 0 or config["ranking_margin"] < 0:
            raise ValueError(f"invalid ranking values in {config['id']}")
    return grid


def expected_summary(summary, config, args, seed):
    return (
        summary.get("seed") == seed
        and summary.get("epochs") == args.epochs
        and summary.get("batch_size") == args.batch_size
        and summary.get("init_mode") == "fresh random initialization"
        and summary.get("init_checkpoint_sha256") == sha256_file(args.checkpoint)
        and summary.get("feedback_json_sha256")
        == sha256_file(args.bootstrap_feedback_json)
        and all(
            summary.get(SUMMARY_KEYS[key]) == config[key]
            for key in CONFIG_KEYS
        )
    )


def run_config(args, config, seed):
    config_root = Path(args.output_root) / config["id"] / f"seed_{seed}"
    output_checkpoint = config_root / "checkpoint.pt"
    output_dir = config_root / "train"
    summary_path = output_dir / "ranking_feedback_train_summary.json"
    if summary_path.is_file() and output_checkpoint.is_file():
        summary = load_json(summary_path)
        if expected_summary(summary, config, args, seed):
            print(f"[resume] E Prover tuning {config['id']} seed={seed}", flush=True)
            return summary
        raise RuntimeError(f"mismatched existing tuning run: {summary_path}")

    command = [
        sys.executable,
        "-m",
        "eprover_experiment.ranking_feedback_train",
        "--init-checkpoint", args.checkpoint,
        "--data-root", args.data_root,
        "--chainy-dir", args.chainy_dir,
        "--test-problems", args.test_problems,
        "--feedback-json", args.bootstrap_feedback_json,
        "--output-checkpoint", output_checkpoint,
        "--output-dir", output_dir,
        "--cache-root", Path(args.output_root) / "cache",
        "--epochs", args.epochs,
        "--batch-size", args.batch_size,
        "--lr", config["feedback_lr"],
        "--weight-decay", config["feedback_weight_decay"],
        "--lr-step", config["feedback_lr_step"],
        "--lr-gamma", config["feedback_lr_gamma"],
        "--ranking-weight", config["ranking_weight"],
        "--ranking-margin", config["ranking_margin"],
        "--seed", seed,
        "--device", args.device,
        "--num-workers", args.num_workers,
        "--reset-model",
    ]
    command = [str(item) for item in command]
    print("[cmd] " + " ".join(shlex.quote(item) for item in command), flush=True)
    subprocess.run(command, check=True)
    summary = load_json(summary_path)
    if not expected_summary(summary, config, args, seed):
        raise RuntimeError(f"invalid tuning summary: {summary_path}")
    return summary


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Select E Prover feedback-training hyperparameters by frozen binary "
            "validation accuracy; no E Prover calls are made during screening."
        )
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--chainy-dir", required=True)
    parser.add_argument("--test-problems", required=True)
    parser.add_argument("--bootstrap-feedback-json", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--grid", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seeds", default="42 123")
    args = parser.parse_args()
    if args.epochs <= 0:
        raise ValueError("tuning epochs must be positive")
    args.seeds = parse_seeds(args.seeds)
    grid = validate_grid(load_json(args.grid))
    root = Path(args.output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)

    rows = []
    ranked_inputs = []
    for config in grid:
        values = []
        for seed in args.seeds:
            summary = run_config(args, config, seed)
            value = float(summary["best_validation_acc"])
            values.append(value)
            rows.append({
                "config_id": config["id"],
                "seed": seed,
                "best_validation_acc": value,
                "best_epoch": summary["best_epoch"],
            })
        ranked_inputs.append({
            "config": config,
            "mean_validation_acc": sum(values) / len(values),
            "validation_values": values,
        })
    ranked = sorted(
        ranked_inputs,
        key=lambda item: (-item["mean_validation_acc"], item["config"]["id"]),
    )
    best = {key: ranked[0]["config"][key] for key in CONFIG_KEYS}
    grid_hash = hashlib.sha256(
        json.dumps(load_json(args.grid), sort_keys=True).encode("utf-8")
    ).hexdigest()
    payload = {
        "schema_version": 1,
        "selection_metric": "mean frozen binary-validation accuracy",
        "eprover_calls_during_tuning": 0,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "bootstrap_feedback_json": str(Path(args.bootstrap_feedback_json).resolve()),
        "bootstrap_feedback_sha256": sha256_file(args.bootstrap_feedback_json),
        "epochs": args.epochs,
        "seeds": args.seeds,
        "rows": rows,
        "ranked_configs": [
            {
                "id": item["config"]["id"],
                "mean_validation_acc": item["mean_validation_acc"],
                "values": item["validation_values"],
            }
            for item in ranked
        ],
        "best_config": best,
        "grid_sha256": grid_hash,
        "claim_boundary": (
            "This screen selects neural feedback-training parameters using frozen "
            "binary validation accuracy. The fixed bootstrap itself is transductive "
            "benchmark feedback. The screen does not tune E Prover strategy, binary, "
            "time limit, K values, or use proof counts as a selector."
        ),
    }
    write_json(payload, root / "tuning_summary.json")
    write_json(
        {"config": best, "grid_sha256": grid_hash, "selection_metric": payload["selection_metric"]},
        root / "best_eprover_config.json",
    )
    env_names = {
        "feedback_lr": "FEEDBACK_LR",
        "feedback_weight_decay": "FEEDBACK_WEIGHT_DECAY",
        "feedback_lr_step": "FEEDBACK_LR_STEP",
        "feedback_lr_gamma": "FEEDBACK_LR_GAMMA",
        "ranking_weight": "RANKING_WEIGHT",
        "ranking_margin": "RANKING_MARGIN",
    }
    env_lines = [
        "# Generated from frozen binary-validation tuning. Do not edit.",
        *[f"export {env_names[key]}={best[key]}" for key in CONFIG_KEYS],
        f"export EPROVER_TUNED_CONFIG={ranked[0]['config']['id']}",
    ]
    (root / "best_eprover_config.env").write_text(
        "\n".join(env_lines) + "\n", encoding="utf-8"
    )
    with (root / "tuning_table.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("config_id", "seed", "best_validation_acc", "best_epoch"),
        )
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# E Prover Feedback Hyperparameter Tuning",
        "",
        "Selection used binary validation ACC; no E Prover test calls were used during screening.",
        "",
        "| Config | Mean validation ACC | Values |",
        "|---|---:|---|",
    ]
    for item in ranked:
        values = ", ".join(f"{value:.6f}" for value in item["validation_values"])
        lines.append(
            f"| {item['config']['id']} | {item['mean_validation_acc']:.6f} | {values} |"
        )
    lines.append(f"\nSelected config: `{ranked[0]['config']['id']}`.")
    (root / "tuning_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[done] selected E Prover feedback config: {ranked[0]['config']['id']}", flush=True)


if __name__ == "__main__":
    main()
