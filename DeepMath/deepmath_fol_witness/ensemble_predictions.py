import argparse
import json


def _load(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _align(payload, ordered_ids):
    raw_ids = payload.get("raw_example_ids") or list(
        range(len(payload["y_true"]))
    )
    index = {int(raw_id): offset for offset, raw_id in enumerate(raw_ids)}
    if set(index) != set(ordered_ids):
        raise ValueError("prediction files cover different raw examples")
    return {
        key: [payload[key][index[raw_id]] for raw_id in ordered_ids]
        for key in ("y_true", "scores", "group_ids")
    }


def main():
    parser = argparse.ArgumentParser(
        description="Average binary prediction scores over random seeds."
    )
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output_json", required=True)
    args = parser.parse_args()

    payloads = [_load(path) for path in args.inputs]
    test_hashes = {payload.get("test_split_sha256") for payload in payloads}
    if len(test_hashes) != 1 or None in test_hashes:
        raise ValueError("prediction files have different or missing test hashes")
    protocol_hashes = {
        payload.get("protocol_manifest_sha256") for payload in payloads
    }
    if len(protocol_hashes) != 1 or None in protocol_hashes:
        raise ValueError(
            "prediction files have different or missing protocol hashes"
        )
    if any(int(payload.get("test_evaluations", 0)) != 1 for payload in payloads):
        raise ValueError("each ensemble member must evaluate the test split once")
    first_ids = payloads[0].get("raw_example_ids") or list(
        range(len(payloads[0]["y_true"]))
    )
    ordered_ids = sorted(int(raw_id) for raw_id in first_ids)
    aligned = [_align(payload, ordered_ids) for payload in payloads]
    labels = aligned[0]["y_true"]
    groups = aligned[0]["group_ids"]
    for item in aligned[1:]:
        if item["y_true"] != labels or item["group_ids"] != groups:
            raise ValueError("prediction labels or theorem groups differ")
    scores = [
        sum(item["scores"][index] for item in aligned) / len(aligned)
        for index in range(len(labels))
    ]
    output = {
        "ensemble": "arithmetic_mean_probability",
        "members": args.inputs,
        "y_true": labels,
        "y_pred": [int(score >= 0.5) for score in scores],
        "scores": scores,
        "group_ids": groups,
        "raw_example_ids": ordered_ids,
        "test_split_sha256": next(iter(test_hashes)),
        "protocol_manifest_sha256": next(iter(protocol_hashes)),
        "test_evaluations": 1,
    }
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)
    print(f"[ensemble-predictions] members={len(payloads)} output={args.output_json}")


if __name__ == "__main__":
    main()
