import argparse
import hashlib
import json
import os
import os.path as osp
from collections import defaultdict

import torch
from torch_geometric.loader import DataLoader

from .dataset import FormulaGraphDataset
from .model import PremiseSelectionModel
from .utils import Statements, load_pickle


def load_examples(path):
    with open(path, "r", encoding="utf-8") as handle:
        text = handle.read().strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def score_dataset(loader, model, device):
    model.eval()
    scores = []
    labels = []
    raw_example_ids = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            _ = model(batch)
            logits = model.last_logits
            scores.extend(torch.softmax(logits, dim=1)[:, 1].detach().cpu().tolist())
            labels.extend(batch.y.detach().cpu().tolist())
            raw_example_ids.extend(batch.raw_example_id.detach().cpu().tolist())
    return scores, labels, raw_example_ids


def group_rankings(examples, scores, labels, raw_example_ids):
    if not (len(scores) == len(labels) == len(raw_example_ids)):
        raise RuntimeError(
            "score export length mismatch: "
            f"scores={len(scores)} labels={len(labels)} ids={len(raw_example_ids)}"
        )
    if len(set(raw_example_ids)) != len(raw_example_ids):
        raise RuntimeError("processed dataset contains duplicate raw_example_id values")

    grouped = defaultdict(list)
    for raw_example_id, score, label in zip(raw_example_ids, scores, labels):
        if raw_example_id < 0 or raw_example_id >= len(examples):
            raise RuntimeError(
                f"raw_example_id {raw_example_id} is outside [0, {len(examples)})"
            )
        example = examples[raw_example_id]
        raw_label = int(example.get("label", label))
        if raw_label != int(label):
            raise RuntimeError(
                f"label mismatch for raw example {raw_example_id}: "
                f"raw={raw_label} processed={label}"
            )
        problem = example.get("problem", example["conj_name"])
        grouped[problem].append(
            {
                "premise": example["prem_name"],
                "score": float(score),
                "label": raw_label,
                "source_problem": example.get(
                    "source_problem", example.get("problem")
                ),
            }
        )
    return grouped


def main():
    parser = argparse.ArgumentParser(description="Export DeepMath per-theorem premise rankings.")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--split", default="test_all")
    parser.add_argument("--statements_file", default="statements")
    parser.add_argument("--conjecture_statements_file", default="")
    parser.add_argument("--node_dict_file", default="node_dict.pkl")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--hidden", default=256, type=int)
    parser.add_argument("--layers", default=3, type=int)
    parser.add_argument("--dropout", default=0.1, type=float)
    parser.add_argument("--type_dim", default=16, type=int)
    parser.add_argument("--n_rules", default=8, type=int)
    parser.add_argument("--batch_size", default=32, type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--rename", action="store_true")
    parser.add_argument(
        "--witness_backend",
        choices=["explicit", "exact_join", "none"],
        default="exact_join",
    )
    parser.add_argument("--legacy_variable_names", action="store_true")
    parser.add_argument(
        "--no_relation_attention", "--no_cross_attn",
        dest="no_relation_attention", action="store_true",
    )
    parser.add_argument("--no_edge_type", action="store_true")
    parser.add_argument("--no_node_rule", action="store_true")
    parser.add_argument("--no_rule_w", action="store_true")
    parser.add_argument("--no_literal_pool", action="store_true")
    parser.add_argument("--disabled_relations", nargs="*", default=[])
    args = parser.parse_args()

    statements_path = osp.join(args.data_root, args.statements_file)
    statements = Statements(statements_path)
    conjecture_statements = Statements(
        osp.join(args.data_root, args.conjecture_statements_file)
        if args.conjecture_statements_file
        else statements_path
    )
    node_dict = load_pickle(osp.join(args.data_root, args.node_dict_file))
    dataset = FormulaGraphDataset(
        osp.join(args.data_root, args.split),
        split_name=args.split,
        statements=statements,
        conjecture_statements=conjecture_statements,
        node_dict=node_dict,
        rename=args.rename,
        witness_backend=args.witness_backend,
        standardize_apart=not args.legacy_variable_names,
        cache_tag=(
            f"{args.statements_file}__"
            f"{args.conjecture_statements_file or args.statements_file}__"
            f"{args.node_dict_file}"
        ),
        disabled_relations=args.disabled_relations,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, follow_batch=["x_s", "x_t"])
    model = PremiseSelectionModel(
        vocab=len(node_dict),
        hidden=args.hidden,
        layers=args.layers,
        n_edge_types=7,
        n_rules=args.n_rules,
        dropout=args.dropout,
        use_cross_attn=not args.no_relation_attention,
        use_edge_type=not args.no_edge_type,
        use_node_rule=not args.no_node_rule,
        use_rule_w=not args.no_rule_w,
        type_dim=args.type_dim,
        witness_backend=args.witness_backend,
        use_literal_pool=not args.no_literal_pool,
    )
    try:
        state = torch.load(
            args.checkpoint, map_location="cpu", weights_only=False
        )
    except TypeError:
        state = torch.load(args.checkpoint, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)
    model.to(args.device)

    raw_path = osp.join(args.data_root, args.split, "raw", f"{args.split}.json")
    examples = load_examples(raw_path)
    scores, labels, raw_example_ids = score_dataset(loader, model, args.device)
    grouped = group_rankings(examples, scores, labels, raw_example_ids)
    rankings = {
        problem: sorted(items, key=lambda x: x["score"], reverse=True)
        for problem, items in grouped.items()
    }
    os.makedirs(osp.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "split": args.split,
                "checkpoint": args.checkpoint,
                "model_input": {
                    "statements_file": args.statements_file,
                    "conjecture_statements_file": (
                        args.conjecture_statements_file or args.statements_file
                    ),
                    "node_dict_file": args.node_dict_file,
                    "witness_backend": args.witness_backend,
                    "disabled_relations": args.disabled_relations,
                },
                "num_raw_examples": len(examples),
                "num_scored_examples": len(scores),
                "num_parse_skipped": len(examples) - len(scores),
                "split_sha256": sha256_file(raw_path),
                "rankings": rankings,
            },
            handle,
            indent=2,
        )
    print(f"[rankings] wrote {args.output_json} problems={len(rankings)}")


if __name__ == "__main__":
    main()
