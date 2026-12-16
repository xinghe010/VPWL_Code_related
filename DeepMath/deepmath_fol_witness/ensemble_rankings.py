import argparse
import json
from collections import defaultdict


def _load(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def main():
    parser = argparse.ArgumentParser(
        description="Average aligned premise scores from multiple random seeds."
    )
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output_json", required=True)
    args = parser.parse_args()

    payloads = [_load(path) for path in args.inputs]
    accum = defaultdict(lambda: defaultdict(list))
    labels = {}
    for payload in payloads:
        for problem, items in payload["rankings"].items():
            for item in items:
                premise = item["premise"]
                key = (problem, premise)
                label = int(item.get("label", 0))
                if key in labels and labels[key] != label:
                    raise ValueError(f"label mismatch for {problem}/{premise}")
                labels[key] = label
                accum[problem][premise].append(float(item["score"]))

    expected = len(payloads)
    rankings = {}
    for problem, premise_scores in accum.items():
        items = []
        for premise, scores in premise_scores.items():
            if len(scores) != expected:
                raise ValueError(
                    f"{problem}/{premise} appears in {len(scores)}/{expected} runs"
                )
            items.append({
                "premise": premise,
                "score": sum(scores) / expected,
                "label": labels[(problem, premise)],
            })
        rankings[problem] = sorted(
            items, key=lambda item: item["score"], reverse=True
        )

    output = {
        "method": "mean_score_ensemble",
        "members": args.inputs,
        "split": payloads[0].get("split", "test_all"),
        "rankings": rankings,
    }
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)
    print(
        f"[ensemble] members={expected} problems={len(rankings)} "
        f"output={args.output_json}"
    )


if __name__ == "__main__":
    main()
