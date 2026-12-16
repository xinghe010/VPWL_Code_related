"""Apply Holm's family-wise error correction to paired comparisons."""

import argparse
import json
import os
import os.path as osp


def _load(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def holm_adjust(records, alpha=0.05):
    """Return records augmented with monotone Holm-adjusted p-values."""
    ordered = sorted(
        (dict(record) for record in records),
        key=lambda item: float(item["p_value"]),
    )
    running = 0.0
    total = len(ordered)
    for rank, record in enumerate(ordered, start=1):
        adjusted = min(
            1.0,
            (total - rank + 1) * float(record["p_value"]),
        )
        running = max(running, adjusted)
        record["holm_adjusted_p"] = running
        record["reject_at_alpha"] = running <= alpha
        record["holm_rank"] = rank
    return sorted(
        ordered,
        key=lambda item: (item["source"], item.get("topk", -1)),
    )


def main():
    parser = argparse.ArgumentParser(
        description="Holm-correct a family of paired McNemar tests."
    )
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument(
        "--kind", choices=["classification", "eprover"], required=True
    )
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()

    records = []
    for path in args.inputs:
        payload = _load(path)
        source = osp.splitext(osp.basename(path))[0]
        if args.kind == "classification":
            records.append(
                {
                    "source": source,
                    "p_value": float(payload["mcnemar_exact"]["p_value"]),
                    "test": "McNemar exact",
                }
            )
        else:
            for topk, comparison in payload["comparisons"].items():
                records.append(
                    {
                        "source": source,
                        "topk": int(topk),
                        "p_value": float(
                            comparison["mcnemar_exact"]["p_value"]
                        ),
                        "test": "McNemar exact on paired theorem outcomes",
                    }
                )
    output = {
        "method": "Holm step-down family-wise error correction",
        "alpha": args.alpha,
        "family_size": len(records),
        "comparisons": holm_adjust(records, args.alpha),
    }
    output_path = osp.abspath(args.output_json)
    os.makedirs(osp.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
