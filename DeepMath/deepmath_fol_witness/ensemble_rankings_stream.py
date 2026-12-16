import argparse
import json
import os
import os.path as osp


def main():
    parser = argparse.ArgumentParser(
        description="Line-aligned score ensemble for large ranking JSONL files."
    )
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output_jsonl", required=True)
    args = parser.parse_args()
    handles = [open(path, "r", encoding="utf-8") for path in args.inputs]
    partial = args.output_jsonl + ".partial"
    os.makedirs(osp.dirname(args.output_jsonl), exist_ok=True)
    count = 0
    try:
        with open(partial, "w", encoding="utf-8") as output:
            while True:
                lines = [handle.readline() for handle in handles]
                if not any(lines):
                    break
                if not all(lines):
                    raise ValueError("ensemble ranking files have different lengths")
                records = [json.loads(line) for line in lines]
                problem = records[0]["problem"]
                if any(record["problem"] != problem for record in records[1:]):
                    raise ValueError("ensemble ranking files have different order")
                score_maps = [
                    {item["premise"]: item for item in record["items"]}
                    for record in records
                ]
                premises = set(score_maps[0])
                if any(set(score_map) != premises for score_map in score_maps[1:]):
                    raise ValueError(f"candidate mismatch for {problem}")
                items = []
                for premise in premises:
                    source_items = [score_map[premise] for score_map in score_maps]
                    labels = {int(item.get("label", 0)) for item in source_items}
                    if len(labels) != 1:
                        raise ValueError(f"label mismatch for {problem}/{premise}")
                    items.append({
                        **source_items[0],
                        "score": sum(float(item["score"]) for item in source_items)
                        / len(source_items),
                    })
                record = {
                    **records[0],
                    "items": sorted(
                        items,
                        key=lambda item: (-item["score"], item["premise"]),
                    ),
                    "ensemble_members": args.inputs,
                }
                output.write(json.dumps(record) + "\n")
                count += 1
                if count % 100 == 0:
                    print(f"[ensemble-stream] problems={count}", flush=True)
    finally:
        for handle in handles:
            handle.close()
    os.replace(partial, args.output_jsonl)
    print(f"[ensemble-stream] wrote {args.output_jsonl} problems={count}")


if __name__ == "__main__":
    main()
