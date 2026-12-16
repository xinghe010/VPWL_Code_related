import argparse
import json
import os
import os.path as osp
import re
from collections import OrderedDict

import torch
from torch_geometric.loader import DataLoader

from .dataset import PairData
from .formula_parser import fof_formula_transformer
from .graph import Graph, NODE_KIND_VARIABLE, parent_edge_type
from .model import PremiseSelectionModel
from .provenance import sha256_file, stable_json_sha256, write_json_atomic
from .rerank_provenance import build_rerank_contract, load_completed_partial
from .unification_feature import (
    REL_NAMES,
    SIM_RELATION_SET,
    STRICT_RELATION_SET,
    build_exact_join_witness,
    build_indexed_cross_graph_edges,
)
from .utils import Statements, load_pickle


class PairBuilder:
    def __init__(
        self,
        node_dict,
        witness_backend,
        standardize_apart,
        disabled_relations,
    ):
        self.node_dict = node_dict
        self.witness_backend = witness_backend
        self.standardize_apart = standardize_apart
        self.disabled = {
            REL_NAMES.index(name) for name in disabled_relations
        }

    def encode(self, graph):
        node_to_index = {node: index for index, node in enumerate(graph)}
        token_ids, top, middle, bottom, top_rel, bottom_rel = [], [], [], [], [], []
        literal_mask = []
        for node in graph:
            token = (
                "VAR"
                if node.kind == NODE_KIND_VARIABLE and "VAR" in self.node_dict
                else node.name
            )
            unknown = self.node_dict.get("<UNK>", self.node_dict.get("UNK", 0))
            token_ids.append(self.node_dict.get(token, unknown))
            literal_mask.append(1.0 if node.is_literal_root else 0.0)
            for child in node.children:
                if child.children:
                    for grandchild in child.children:
                        top.append(node_to_index[node])
                        middle.append(node_to_index[child])
                        bottom.append(node_to_index[grandchild])
                        top_rel.append(parent_edge_type(node.name))
                        bottom_rel.append(parent_edge_type(child.name))
        if not top:
            top, middle, bottom = [0], [0], [0]
            top_rel, bottom_rel = [6], [6]
        return (
            torch.tensor(token_ids, dtype=torch.long),
            torch.tensor([top, middle, bottom], dtype=torch.long),
            torch.tensor(top_rel, dtype=torch.long),
            torch.tensor(bottom_rel, dtype=torch.long),
            torch.tensor(literal_mask, dtype=torch.float),
        )

    def _keep(self, relations):
        return torch.tensor(
            [int(relation) not in self.disabled for relation in relations.tolist()],
            dtype=torch.bool,
        )

    def build(
        self,
        conjecture_graph,
        premise_graph,
        label,
        raw_id,
        conjecture_encoding=None,
    ):
        if conjecture_encoding is None:
            conjecture_encoding = self.encode(conjecture_graph)
        cx, ci, c_top, c_bottom, c_literal = conjecture_encoding
        px, pi, p_top, p_bottom, p_literal = self.encode(premise_graph)
        join_args = {
            "join_node_s": torch.empty(0, dtype=torch.long),
            "join_slot_s": torch.empty(0, dtype=torch.long),
            "join_node_t": torch.empty(0, dtype=torch.long),
            "join_slot_t": torch.empty(0, dtype=torch.long),
            "join_rel": torch.empty(0, dtype=torch.long),
            "join_weight": torch.empty(0, dtype=torch.float),
            "join_owner": torch.empty(0, dtype=torch.long),
        }
        if self.witness_backend == "exact_join":
            witness = build_exact_join_witness(
                conjecture_graph,
                premise_graph,
                standardize_apart=self.standardize_apart,
            )
            residual_keep = torch.tensor([
                int(relation) in STRICT_RELATION_SET
                and int(relation) not in self.disabled
                for relation in witness["residual_edge_type"].tolist()
            ], dtype=torch.bool)
            cross_index = witness["residual_edge_index"][:, residual_keep]
            cross_type = witness["residual_edge_type"][residual_keep]
            cross_weight = witness["residual_edge_weight"][residual_keep]
            old_rel = witness["join_rel"]
            slot_keep = torch.tensor([
                int(relation) in SIM_RELATION_SET
                and int(relation) not in self.disabled
                for relation in old_rel.tolist()
            ], dtype=torch.bool)
            remap = torch.full((old_rel.numel(),), -1, dtype=torch.long)
            remap[slot_keep] = torch.arange(int(slot_keep.sum()), dtype=torch.long)
            keep_s = (
                slot_keep[witness["join_slot_s"]]
                if witness["join_slot_s"].numel()
                else torch.empty(0, dtype=torch.bool)
            )
            keep_t = (
                slot_keep[witness["join_slot_t"]]
                if witness["join_slot_t"].numel()
                else torch.empty(0, dtype=torch.bool)
            )
            join_node_s = witness["join_node_s"][keep_s]
            join_slot_s = remap[witness["join_slot_s"][keep_s]]
            join_node_t = witness["join_node_t"][keep_t]
            join_slot_t = remap[witness["join_slot_t"][keep_t]]
            join_rel = old_rel[slot_keep]
            join_weight = witness["join_weight"][slot_keep]
            join_args = {
                "join_node_s": join_node_s,
                "join_slot_s": join_slot_s,
                "join_node_t": join_node_t,
                "join_slot_t": join_slot_t,
                "join_rel": join_rel,
                "join_weight": join_weight,
                "join_owner": torch.zeros(join_rel.size(0), dtype=torch.long),
            }
        elif self.witness_backend == "explicit":
            cross_index, cross_type, cross_weight = build_indexed_cross_graph_edges(
                conjecture_graph,
                premise_graph,
                standardize_apart=self.standardize_apart,
            )
            keep = self._keep(cross_type)
            cross_index = cross_index[:, keep]
            cross_type = cross_type[keep]
            cross_weight = cross_weight[keep]
        else:
            cross_index = torch.empty((2, 0), dtype=torch.long)
            cross_type = torch.empty(0, dtype=torch.long)
            cross_weight = torch.empty(0, dtype=torch.float)
        return PairData(
            x_s=cx,
            term_walk_index_s=ci,
            rt_tm_s=c_top,
            rt_mb_s=c_bottom,
            x_t=px,
            term_walk_index_t=pi,
            rt_tm_t=p_top,
            rt_mb_t=p_bottom,
            cross_edge_index=cross_index,
            cross_edge_type=cross_type,
            cross_edge_weight=cross_weight,
            literal_mask_s=c_literal,
            literal_mask_t=p_literal,
            y=torch.tensor([int(label)], dtype=torch.long),
            pair_weight=torch.tensor([1.0], dtype=torch.float),
            group_id=torch.tensor([0], dtype=torch.long),
            proof_used=torch.tensor([int(label)], dtype=torch.long),
            raw_example_id=torch.tensor([raw_id], dtype=torch.long),
            **join_args,
        )


class GraphCache:
    def __init__(self, statements, capacity=50000):
        self.statements = statements
        self.capacity = capacity
        self.cache = OrderedDict()

    def get(self, name):
        if name in self.cache:
            graph = self.cache.pop(name)
            self.cache[name] = graph
            return graph
        graph = Graph(
            fof_formula_transformer(self.statements[name]), rename=False
        ).graph
        self.cache[name] = graph
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return graph


def _load_state(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def main():
    parser = argparse.ArgumentParser(
        description="Stream Proof-Witness reranking over a large candidate JSONL."
    )
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--candidates_jsonl", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--statements_file", default="statements")
    parser.add_argument("--conjecture_statements_file", default="")
    parser.add_argument("--node_dict_file", default="node_dict.pkl")
    parser.add_argument(
        "--witness_backend",
        choices=["explicit", "exact_join", "none"],
        default="exact_join",
    )
    parser.add_argument("--disabled_relations", nargs="*", default=[])
    parser.add_argument("--no_literal_pool", action="store_true")
    parser.add_argument(
        "--no_relation_attention", "--no_cross_attn",
        dest="no_relation_attention", action="store_true",
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--build_chunk", type=int, default=256)
    parser.add_argument("--graph_cache", type=int, default=50000)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--type_dim", type=int, default=16)
    parser.add_argument("--n_rules", type=int, default=8)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    contract = build_rerank_contract(args)
    contract_hash = stable_json_sha256(contract)
    partial = args.output_jsonl + ".partial"
    manifest_path = args.output_jsonl + ".manifest.json"
    existing_manifest = None
    if osp.isfile(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as handle:
            existing_manifest = json.load(handle)
    existing_output = osp.isfile(args.output_jsonl)
    existing_partial = osp.isfile(partial)
    if args.resume and (existing_output or existing_partial or existing_manifest):
        if existing_manifest is None:
            raise ValueError(
                "Existing reranking output has no provenance manifest. Use a "
                "new output path or remove the old ranking artifacts explicitly."
            )
        if (
            existing_manifest.get("contract") != contract
            or existing_manifest.get("contract_sha256") != contract_hash
        ):
            raise ValueError(
                "Existing reranking output was produced from a different "
                "checkpoint, candidate file, statement corpus, model setting, "
                "or source revision. Use a new output path."
            )
        if existing_manifest.get("status") == "complete":
            expected_output_hash = existing_manifest.get("output", {}).get(
                "sha256"
            )
            if not existing_output or expected_output_hash != sha256_file(
                args.output_jsonl
            ):
                raise ValueError(
                    "Completed reranking output does not match its manifest"
                )
            print(
                f"[rerank-resume] verified complete output={args.output_jsonl}",
                flush=True,
            )
            return
    running_manifest = {
        "protocol": "deepmath_lpwl_rerank_v1",
        "status": "running",
        "contract": contract,
        "contract_sha256": contract_hash,
    }
    write_json_atomic(running_manifest, manifest_path)

    premise_statements = Statements(
        osp.join(args.data_root, args.statements_file)
    )
    conjecture_statements = Statements(
        osp.join(args.data_root, args.conjecture_statements_file)
        if args.conjecture_statements_file
        else osp.join(args.data_root, args.statements_file)
    )
    node_dict = load_pickle(osp.join(args.data_root, args.node_dict_file))
    model = PremiseSelectionModel(
        vocab=len(node_dict),
        hidden=args.hidden,
        layers=args.layers,
        n_edge_types=7,
        n_rules=args.n_rules,
        type_dim=args.type_dim,
        witness_backend=args.witness_backend,
        use_cross_attn=not args.no_relation_attention,
        use_literal_pool=not args.no_literal_pool,
    )
    state = _load_state(args.checkpoint)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)
    device = torch.device(args.device)
    model.to(device).eval()
    builder = PairBuilder(
        node_dict,
        args.witness_backend,
        True,
        args.disabled_relations,
    )
    conjecture_cache = GraphCache(conjecture_statements, capacity=10000)
    premise_cache = GraphCache(premise_statements, capacity=args.graph_cache)

    completed = set()
    if args.resume and osp.isfile(partial):
        completed = load_completed_partial(partial, contract_hash)
        print(f"[rerank-resume] completed={len(completed)}", flush=True)
    mode = "a" if completed else "w"
    os.makedirs(osp.dirname(args.output_jsonl) or ".", exist_ok=True)
    processed = len(completed)
    with open(partial, mode, encoding="utf-8") as output_handle, open(
        args.candidates_jsonl, "r", encoding="utf-8"
    ) as input_handle:
        for line in input_handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record["problem"] in completed:
                continue
            conjecture_graph = conjecture_cache.get(record["conjecture"])
            conjecture_encoding = builder.encode(conjecture_graph)
            scored = []
            items = record["items"]
            for start in range(0, len(items), args.build_chunk):
                chunk = items[start : start + args.build_chunk]
                pair_data = [
                    builder.build(
                        conjecture_graph,
                        premise_cache.get(item["premise"]),
                        item.get("label", 0),
                        start + offset,
                        conjecture_encoding,
                    )
                    for offset, item in enumerate(chunk)
                ]
                loader = DataLoader(
                    pair_data,
                    batch_size=args.batch_size,
                    follow_batch=["x_s", "x_t"],
                )
                chunk_scores = []
                with torch.no_grad():
                    for batch in loader:
                        batch = batch.to(device)
                        model(batch)
                        chunk_scores.extend(
                            torch.softmax(model.last_logits, dim=1)[:, 1]
                            .cpu()
                            .tolist()
                        )
                for item, score in zip(chunk, chunk_scores):
                    scored.append({**item, "score": float(score)})
            record["items"] = sorted(
                scored,
                key=lambda item: (-item["score"], item["premise"]),
            )
            record["checkpoint"] = args.checkpoint
            record["witness_backend"] = args.witness_backend
            record["rerank_contract_sha256"] = contract_hash
            output_handle.write(json.dumps(record) + "\n")
            output_handle.flush()
            processed += 1
            print(
                f"[rerank] problems={processed} current={record['problem']} "
                f"candidates={len(items)}",
                flush=True,
            )
    os.replace(partial, args.output_jsonl)
    completed_manifest = {
        **running_manifest,
        "status": "complete",
        "output": {
            "path": osp.abspath(args.output_jsonl),
            "sha256": sha256_file(args.output_jsonl),
            "records": processed,
        },
    }
    write_json_atomic(completed_manifest, manifest_path)
    print(f"[rerank] wrote {args.output_jsonl}")


if __name__ == "__main__":
    main()
