import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eprover_experiment.common import sha256_file
from lpwl_v72.protocol import resolve_split_file


def _same_number(actual, expected, tolerance=1e-12):
    return abs(float(actual) - float(expected)) <= tolerance


def validate(args):
    summary_path = Path(args.summary)
    predictions_path = Path(args.predictions)
    checkpoint_path = Path(args.checkpoint)
    for path in (summary_path, predictions_path, checkpoint_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    if summary.get("protocol_profile") != "conjecture_disjoint":
        raise RuntimeError("completed run is not conjecture-disjoint")
    if summary.get("ablation") != "full":
        raise RuntimeError("completed run is not Full LPWL")
    if summary.get("test_evaluations") != 1:
        raise RuntimeError("completed run did not evaluate test exactly once")
    run_args = summary.get("args", {})
    expected_exact = {
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "hidden": args.hidden,
        "layers": args.layers,
        "lr_step": args.lr_step,
        "n_rules": args.n_rules,
        "type_dim": args.type_dim,
    }
    mismatches = [
        f"{name}: {run_args.get(name)!r} != {value!r}"
        for name, value in expected_exact.items()
        if run_args.get(name) != value
    ]
    expected_float = {
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "lr_gamma": args.lr_gamma,
        "dropout": args.dropout,
    }
    mismatches.extend(
        f"{name}: {run_args.get(name)!r} != {value!r}"
        for name, value in expected_float.items()
        if run_args.get(name) is None or not _same_number(run_args[name], value)
    )
    if mismatches:
        raise RuntimeError("completed run configuration mismatch: " + "; ".join(mismatches))

    test_path = resolve_split_file(args.data_root, "test")
    expected_test_hash = sha256_file(test_path)
    if predictions.get("test_split_sha256") != expected_test_hash:
        raise RuntimeError("completed predictions belong to a different test split")
    lengths = {
        name: len(predictions.get(name, []))
        for name in ("sample_index", "conjecture", "premise", "y_true", "y_pred", "positive_score")
    }
    if len(set(lengths.values())) != 1 or not next(iter(lengths.values())):
        raise RuntimeError(f"completed prediction arrays are incomplete: {lengths}")
    return {
        "status": "ok",
        "summary": str(summary_path.resolve()),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "test_split_sha256": expected_test_hash,
        "prediction_count": lengths["y_true"],
    }


def build_parser():
    parser = argparse.ArgumentParser(description="Validate a resumable unseen-conjecture run.")
    parser.add_argument("--summary", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--hidden", type=int, required=True)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--weight-decay", type=float, required=True)
    parser.add_argument("--lr-step", type=int, required=True)
    parser.add_argument("--lr-gamma", type=float, required=True)
    parser.add_argument("--dropout", type=float, required=True)
    parser.add_argument("--type-dim", type=int, required=True)
    parser.add_argument("--n-rules", type=int, required=True)
    return parser


def main():
    args = build_parser().parse_args()
    print(json.dumps(validate(args), indent=2), flush=True)


if __name__ == "__main__":
    main()
