import argparse
import json

from .statistics_utils import binary_metrics, mcnemar_exact


def load_preds(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def main():
    parser = argparse.ArgumentParser(description="Compare two prediction files with McNemar exact test.")
    parser.add_argument("--ours", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--output_json", required=True)
    args = parser.parse_args()
    ours = load_preds(args.ours)
    base = load_preds(args.baseline)
    y_true = ours["y_true"]
    if y_true != base["y_true"]:
        raise ValueError("Prediction files use different y_true order; compare on the same split/export order.")
    ours_pred = ours["y_pred"]
    base_pred = base["y_pred"]
    ours_correct = [y == p for y, p in zip(y_true, ours_pred)]
    base_correct = [y == p for y, p in zip(y_true, base_pred)]
    result = {
        "ours_metrics": binary_metrics(y_true, ours_pred, ours.get("scores")),
        "baseline_metrics": binary_metrics(y_true, base_pred, base.get("scores")),
        "mcnemar_exact": mcnemar_exact(ours_correct, base_correct),
    }
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
