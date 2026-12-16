import argparse
import json
import os.path as osp
from collections import defaultdict

from .formula_parser import fof_formula_transformer
from .graph import Graph
from .statistics_utils import (
    binary_metrics,
    ranking_group_bootstrap_ci,
    ranking_metrics,
)
from .utils import Statements


def _load(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _graph_depth(graph):
    memo = {}

    def depth(node):
        if node.id in memo:
            return memo[node.id]
        memo[node.id] = 1 + max(
            (depth(parent) for parent in node.parents), default=0
        )
        return memo[node.id]

    return max((depth(node) for node in graph), default=0)


def _node_bin(value):
    if value <= 32:
        return "1-32"
    if value <= 64:
        return "33-64"
    if value <= 128:
        return "65-128"
    return "129+"


def _depth_bin(value):
    if value <= 4:
        return "1-4"
    if value <= 8:
        return "5-8"
    return "9+"


def _clause_bin(value):
    if value <= 2:
        return "1-2"
    if value <= 5:
        return "3-5"
    return "6+"


def main():
    parser = argparse.ArgumentParser(
        description="Report theorem-grouped metrics by FOL graph complexity."
    )
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--statements_file", default="statements_clausal")
    parser.add_argument(
        "--conjecture_statements_file",
        default="statements_clausal_negated",
    )
    parser.add_argument(
        "--clause_manifest", default="clause_lifting_manifest.json"
    )
    parser.add_argument("--output_json", required=True)
    parser.add_argument(
        "--ks", nargs="+", type=int,
        default=[32, 64, 128, 256, 512, 1024],
    )
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    predictions = _load(args.predictions)
    examples = _load(
        osp.join(args.data_root, args.split, "raw", f"{args.split}.json")
    )
    raw_ids = predictions.get("raw_example_ids") or list(
        range(len(predictions["y_true"]))
    )
    conjectures = Statements(
        osp.join(args.data_root, args.conjecture_statements_file)
    )
    manifest = _load(osp.join(args.data_root, args.clause_manifest))
    clause_counts = manifest["clause_counts"]["negated_conjecture"]

    graph_cache = {}
    group_descriptors = {}
    for raw_id in raw_ids:
        example = examples[raw_id]
        problem = example["problem"]
        if problem in group_descriptors:
            continue
        name = example["conj_name"]
        if name not in graph_cache:
            graph_cache[name] = Graph(
                fof_formula_transformer(conjectures[name]), rename=False
            ).graph
        graph = graph_cache[name]
        group_descriptors[problem] = {
            "nodes": len(graph),
            "depth": _graph_depth(graph),
            "clauses": int(clause_counts[name]),
        }

    families = {
        "conjecture_nodes": lambda descriptor: _node_bin(descriptor["nodes"]),
        "conjecture_depth": lambda descriptor: _depth_bin(descriptor["depth"]),
        "conjecture_clauses": lambda descriptor: _clause_bin(descriptor["clauses"]),
    }
    output = {}
    for family, bin_function in families.items():
        buckets = defaultdict(list)
        for prediction_index, raw_id in enumerate(raw_ids):
            problem = examples[raw_id]["problem"]
            buckets[bin_function(group_descriptors[problem])].append(
                prediction_index
            )
        output[family] = {}
        for bucket, indices in sorted(buckets.items()):
            y_true = [predictions["y_true"][index] for index in indices]
            y_pred = [predictions["y_pred"][index] for index in indices]
            scores = [predictions["scores"][index] for index in indices]
            original_groups = [
                predictions["group_ids"][index] for index in indices
            ]
            group_map = {
                group: new_id
                for new_id, group in enumerate(sorted(set(original_groups)))
            }
            groups = [group_map[group] for group in original_groups]
            output[family][bucket] = {
                "pairs": len(indices),
                "theorems": len(group_map),
                "binary": binary_metrics(y_true, y_pred, scores),
                "ranking": ranking_metrics(y_true, scores, groups, ks=args.ks),
                "ranking_bootstrap95": ranking_group_bootstrap_ci(
                    y_true,
                    scores,
                    groups,
                    ks=args.ks,
                    n_boot=args.bootstrap,
                    seed=args.seed,
                ),
            }
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)
    print(f"[stratified] wrote {args.output_json}")


if __name__ == "__main__":
    main()
