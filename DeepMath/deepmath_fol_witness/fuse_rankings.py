import argparse
import json
import os
import os.path as osp

from .provenance import sha256_file, stable_json_sha256, write_json_atomic


def _rank_scores(items, key):
    ordered = sorted(
        range(len(items)),
        key=lambda index: (-float(items[index].get(key, 0.0)), items[index]["premise"]),
    )
    denominator = max(1, len(items) - 1)
    scores = [0.0] * len(items)
    for rank, index in enumerate(ordered):
        scores[index] = 1.0 - rank / denominator
    return scores


def fuse_record(record, alpha):
    items = record["items"]
    bm25 = _rank_scores(items, "retrieval_score")
    neural = _rank_scores(items, "score")
    fused = []
    for index, item in enumerate(items):
        score = (1.0 - alpha) * bm25[index] + alpha * neural[index]
        fused.append(
            {
                **item,
                "bm25_rank_score": bm25[index],
                "lpwl_rank_score": neural[index],
                "score": score,
            }
        )
    return {
        **record,
        "fusion": {
            "method": "rank_normalized_linear_fusion",
            "alpha_lpwl": alpha,
            "alpha_bm25": 1.0 - alpha,
        },
        "items": sorted(
            fused, key=lambda item: (-item["score"], item["premise"])
        ),
    }


def _fusion_contract(input_jsonl, alpha, tuning_json="", source_path=__file__):
    contract = {
        "schema_version": 1,
        "stage": "bm25_lpwl_rank_fusion",
        "method": "rank_normalized_linear_fusion",
        "alpha_lpwl": float(alpha),
        "alpha_bm25": 1.0 - float(alpha),
        "input": {
            "path": osp.abspath(input_jsonl),
            "sha256": sha256_file(input_jsonl),
        },
        "source_sha256": sha256_file(source_path),
        "tie_break": "score_desc_then_premise_name_asc",
    }
    if tuning_json:
        contract["tuning"] = {
            "path": osp.abspath(tuning_json),
            "sha256": sha256_file(tuning_json),
        }
    return contract


def main():
    parser = argparse.ArgumentParser(
        description="Fuse BM25 and LPWL ranks without changing the candidate set."
    )
    parser.add_argument("--input_jsonl", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--tuning_json", default="")
    parser.add_argument("--reuse_if_valid", action="store_true")
    args = parser.parse_args()
    if not 0.0 <= args.alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    if args.tuning_json:
        with open(args.tuning_json, "r", encoding="utf-8") as handle:
            tuning = json.load(handle)
        tuned_alpha = float(tuning["best_alpha_lpwl"])
        if abs(tuned_alpha - args.alpha) > 1e-12:
            raise ValueError(
                "fusion alpha differs from the validation-selected tuning result"
            )

    contract = _fusion_contract(
        args.input_jsonl, args.alpha, tuning_json=args.tuning_json
    )
    contract_hash = stable_json_sha256(contract)
    manifest_path = args.output_jsonl + ".manifest.json"
    if args.reuse_if_valid and osp.isfile(args.output_jsonl) and osp.isfile(
        manifest_path
    ):
        with open(manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if (
            manifest.get("contract") == contract
            and manifest.get("contract_sha256") == contract_hash
            and manifest.get("status") == "complete"
            and manifest.get("output", {}).get("sha256")
            == sha256_file(args.output_jsonl)
        ):
            print(f"[fusion-reuse] verified {args.output_jsonl}")
            return

    count = 0
    os.makedirs(osp.dirname(args.output_jsonl) or ".", exist_ok=True)
    partial = args.output_jsonl + ".partial"
    with open(args.input_jsonl, "r", encoding="utf-8") as source, open(
        partial, "w", encoding="utf-8"
    ) as destination:
        for line in source:
            if not line.strip():
                continue
            fused = fuse_record(json.loads(line), args.alpha)
            fused["fusion_contract_sha256"] = contract_hash
            destination.write(json.dumps(fused) + "\n")
            count += 1
    os.replace(partial, args.output_jsonl)
    write_json_atomic(
        {
            "protocol": "deepmath_rank_fusion_v1",
            "status": "complete",
            "contract": contract,
            "contract_sha256": contract_hash,
            "output": {
                "path": osp.abspath(args.output_jsonl),
                "sha256": sha256_file(args.output_jsonl),
                "records": count,
            },
        },
        manifest_path,
    )
    print(
        f"[fusion] records={count} alpha_lpwl={args.alpha:.3f} "
        f"output={args.output_jsonl}"
    )


if __name__ == "__main__":
    main()
