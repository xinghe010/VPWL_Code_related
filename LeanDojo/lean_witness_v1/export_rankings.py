import argparse
import json
import os
import os.path as osp
from collections import defaultdict

import torch
from torch_geometric.loader import DataLoader

from .dataset import LeanStatePremiseDataset, LeanTexts
from .io import load_pickle
from .lean_witness_feature import REL_NAMES
from .model import PremiseSelectionModel


def load_examples(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def score_dataset(loader, model, device, amp=False):
    model.eval()
    scores = []
    labels = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=bool(amp and device.type == "cuda")):
                _ = model(batch)
                logits = model.last_logits
            scores.extend(torch.softmax(logits, dim=1)[:, 1].detach().cpu().tolist())
            labels.extend(batch.y.detach().cpu().tolist())
    return scores, labels


def main():
    parser = argparse.ArgumentParser(description="Export LeanDojo state-level premise rankings.")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--hidden", default=256, type=int)
    parser.add_argument("--layers", default=3, type=int)
    parser.add_argument("--dropout", default=0.1, type=float)
    parser.add_argument("--type_dim", default=16, type=int)
    parser.add_argument("--n_rules", default=8, type=int)
    parser.add_argument("--batch_size", default=32, type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--witness_backend", choices=["none", "explicit", "factorized"], default="factorized")
    parser.add_argument("--factor_rank", default=32, type=int)
    parser.add_argument("--disable_relations", nargs="*", choices=REL_NAMES, default=[])
    parser.add_argument("--no_factor_relation_gate", action="store_true")
    parser.add_argument("--factor_raw_dot", action="store_true")
    parser.add_argument("--factor_one_way", action="store_true")
    parser.add_argument("--keep_full_cross_attn", action="store_true")
    parser.add_argument("--no_reuse_encodings", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument("--graph_cache_size", default=20000, type=int)
    parser.add_argument("--rename", action="store_true")
    parser.add_argument("--no_cross_attn", action="store_true")
    parser.add_argument("--no_edge_type", action="store_true")
    parser.add_argument("--no_node_rule", action="store_true")
    parser.add_argument("--no_rule_w", action="store_true")
    args = parser.parse_args()

    texts = LeanTexts(osp.join(args.data_root, "texts.json"))
    node_dict = load_pickle(osp.join(args.data_root, "node_dict.pkl"))
    dataset = LeanStatePremiseDataset(
        osp.join(args.data_root, args.split),
        split_name=args.split,
        texts=texts,
        node_dict=node_dict,
        rename=args.rename,
        witness_backend=args.witness_backend,
        graph_cache_size=args.graph_cache_size,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        follow_batch=["x_s", "x_t"],
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    use_cross_attn = not args.no_cross_attn
    if args.witness_backend == "factorized" and not args.keep_full_cross_attn:
        use_cross_attn = False
    model = PremiseSelectionModel(
        vocab=len(node_dict),
        hidden=args.hidden,
        layers=args.layers,
        n_edge_types=6,
        n_rules=args.n_rules,
        dropout=args.dropout,
        use_cross_attn=use_cross_attn,
        use_edge_type=not args.no_edge_type,
        use_node_rule=not args.no_node_rule,
        use_rule_w=not args.no_rule_w,
        type_dim=args.type_dim,
        witness_backend=args.witness_backend,
        factor_rank=args.factor_rank,
        reuse_encodings=(
            args.witness_backend in {"none", "factorized"} and not args.no_reuse_encodings
        ),
        disabled_relations=args.disable_relations,
        factor_use_relation_gate=not args.no_factor_relation_gate,
        factor_use_raw_dot=args.factor_raw_dot,
        factor_bidirectional=not args.factor_one_way,
    )
    state = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(state)
    device = torch.device(args.device)
    model.to(device)

    raw_path = osp.join(args.data_root, args.split, "raw", f"{args.split}.json")
    examples = load_examples(raw_path)
    scores, labels = score_dataset(loader, model, device, amp=args.amp)
    if not (len(examples) == len(scores) == len(labels)):
        raise RuntimeError(
            "ranking export length mismatch: "
            f"examples={len(examples)} scores={len(scores)} labels={len(labels)}"
        )
    grouped = defaultdict(list)
    for example, score, label in zip(examples, scores, labels):
        grouped[example["problem"]].append(
            {
                "premise": example["prem_name"],
                "score": float(score),
                "model_score": float(score),
                "label": int(example.get("label", label)),
                "state_name": example["state_name"],
                "theorem_full_name": example["theorem_full_name"],
                "premise_full_name": example["premise_full_name"],
                "candidate_source": example.get("candidate_source", "unknown"),
                "candidate_retriever": example.get("candidate_retriever"),
                "candidate_rank": example.get("candidate_rank"),
                "retrieval_score": example.get("retrieval_score"),
                "num_total_positives": example.get(
                    "num_total_positives", int(example.get("label", label))
                ),
            }
        )

    rankings = {
        problem: sorted(items, key=lambda x: x["score"], reverse=True)
        for problem, items in grouped.items()
    }
    candidate_retriever = examples[0].get("candidate_retriever") if examples else None
    os.makedirs(osp.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "split": args.split,
                "checkpoint": args.checkpoint,
                "method": osp.basename(args.checkpoint),
                "candidate_retriever": candidate_retriever,
                "rankings": rankings,
            },
            handle,
            separators=(",", ":"),
            ensure_ascii=False,
        )
    print(f"[rankings] wrote {args.output_json} groups={len(rankings)}")


if __name__ == "__main__":
    main()
