import argparse
import json
import math
import os


def load(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def exact_mcnemar_p(n_baseline_only, n_ours_only):
    discordant = n_baseline_only + n_ours_only
    if discordant == 0:
        return 1.0
    tail = min(n_baseline_only, n_ours_only)
    probability = sum(
        math.comb(discordant, value) for value in range(tail + 1)
    ) / (2 ** discordant)
    return min(1.0, 2.0 * probability)


def main():
    parser = argparse.ArgumentParser(
        description="Exact paired McNemar test on one identical test split"
    )
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--ours", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    baseline = load(args.baseline)
    ours = load(args.ours)
    if baseline.get("test_split_sha256") != ours.get("test_split_sha256"):
        raise RuntimeError("prediction files are not from the same test split")
    if baseline["y_true"] != ours["y_true"]:
        raise RuntimeError("prediction files have different labels or order")
    if len(baseline["y_pred"]) != len(ours["y_pred"]):
        raise RuntimeError("prediction lengths differ")

    labels = baseline["y_true"]
    baseline_correct = [p == y for p, y in zip(baseline["y_pred"], labels)]
    ours_correct = [p == y for p, y in zip(ours["y_pred"], labels)]
    baseline_only = sum(
        left and not right for left, right in zip(baseline_correct, ours_correct)
    )
    ours_only = sum(
        right and not left for left, right in zip(baseline_correct, ours_correct)
    )
    payload = {
        "test_split_sha256": ours["test_split_sha256"],
        "n": len(labels),
        "baseline_accuracy": sum(baseline_correct) / len(labels),
        "ours_accuracy": sum(ours_correct) / len(labels),
        "baseline_correct_ours_wrong": baseline_only,
        "baseline_wrong_ours_correct": ours_only,
        "discordant": baseline_only + ours_only,
        "exact_two_sided_mcnemar_p": exact_mcnemar_p(baseline_only, ours_only),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
