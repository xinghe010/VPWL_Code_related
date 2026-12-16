import argparse
import copy
import os
import os.path as osp

from .end_to_end_metrics import evaluate
from .io import read_json, write_json


def minmax(values):
    if not values:
        return []
    low = min(values)
    high = max(values)
    if high <= low:
        return [0.0 for _ in values]
    scale = high - low
    return [(value - low) / scale for value in values]


def fuse_payload(payload, retrieval_weight):
    if not 0.0 <= retrieval_weight <= 1.0:
        raise ValueError("retrieval weight must be in [0, 1]")
    result = copy.deepcopy(payload)
    result["method"] = f"{payload.get('method', 'model')}+score_fusion"
    result["fusion_retrieval_weight"] = float(retrieval_weight)
    fused_rankings = {}
    for problem, items in payload.get("rankings", {}).items():
        retrieval_scores = [float(item.get("retrieval_score") or 0.0) for item in items]
        normalized_retrieval = minmax(retrieval_scores)
        fused = []
        for item, retrieval_score in zip(items, normalized_retrieval):
            row = dict(item)
            model_score = float(row.get("model_score", row.get("score", 0.0)))
            score = retrieval_weight * retrieval_score + (1.0 - retrieval_weight) * model_score
            row.update({
                "score": float(score),
                "fused_score": float(score),
                "model_score": model_score,
                "normalized_retrieval_score": float(retrieval_score),
                "fusion_retrieval_weight": float(retrieval_weight),
            })
            fused.append(row)
        fused.sort(
            key=lambda row: (
                -float(row["score"]),
                int(row.get("candidate_rank") or 10 ** 9),
                str(row.get("premise", "")),
            )
        )
        fused_rankings[problem] = fused
    result["rankings"] = fused_rankings
    return result


def tune(valid_payload, lambdas, ranking_ks=(1, 10, 32), candidate_ks=(256,)):
    trials = []
    best = None
    for value in lambdas:
        fused = fuse_payload(valid_payload, value)
        overall, _, _ = evaluate(fused, ranking_ks=ranking_ks, candidate_ks=candidate_ks)
        trial = {"retrieval_weight": float(value), **overall}
        trials.append(trial)
        objective = (
            float(overall.get("recall@1", 0.0)),
            float(overall.get("mrr", 0.0)),
            float(overall.get("recall@10", 0.0)),
            -float(value),
        )
        if best is None or objective > best[0]:
            best = (objective, float(value), fused, overall)
    if best is None:
        raise ValueError("fusion grid is empty")
    return best[1], best[2], best[3], trials


def main():
    parser = argparse.ArgumentParser(
        description="Tune retrieval/model score fusion on validation and apply it to test."
    )
    parser.add_argument("--valid_rankings", required=True)
    parser.add_argument("--test_rankings", required=True)
    parser.add_argument("--output_valid", required=True)
    parser.add_argument("--output_test", required=True)
    parser.add_argument("--output_metadata", required=True)
    parser.add_argument("--lambdas", nargs="+", type=float, default=[0, 0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--ranking_ks", nargs="+", type=int, default=[1, 10, 32])
    parser.add_argument("--candidate_ks", nargs="+", type=int, default=[32, 64, 128, 256])
    args = parser.parse_args()

    valid_payload = read_json(args.valid_rankings)
    test_payload = read_json(args.test_rankings)
    if not valid_payload.get("rankings") or not test_payload.get("rankings"):
        raise ValueError("validation and test ranking payloads must be non-empty")
    if valid_payload.get("candidate_retriever") != test_payload.get("candidate_retriever"):
        raise ValueError("validation/test candidate retrievers do not match")

    selected, fused_valid, valid_metrics, trials = tune(
        valid_payload,
        args.lambdas,
        ranking_ks=args.ranking_ks,
        candidate_ks=args.candidate_ks,
    )
    fused_test = fuse_payload(test_payload, selected)
    for path in (args.output_valid, args.output_test, args.output_metadata):
        directory = osp.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
    write_json(fused_valid, args.output_valid)
    write_json(fused_test, args.output_test)
    write_json(
        {
            "selection_split": "validation",
            "objective_order": ["recall@1", "mrr", "recall@10"],
            "selected_retrieval_weight": selected,
            "selected_validation_metrics": valid_metrics,
            "grid": trials,
            "valid_rankings": osp.abspath(args.valid_rankings),
            "test_rankings": osp.abspath(args.test_rankings),
        },
        args.output_metadata,
    )
    print(
        f"[fusion] selected_retrieval_weight={selected:.2f} "
        f"valid_r@1={valid_metrics.get('recall@1', 0.0):.4f} "
        f"valid_mrr={valid_metrics.get('mrr', 0.0):.4f}"
    )


if __name__ == "__main__":
    main()
