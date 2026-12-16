import json
import re

import torch
from torch_geometric.data import InMemoryDataset, Data

from .formula_parser import fof_formula_transformer
from .graph import Graph, NODE_KIND_VARIABLE, parent_edge_type
from .unification_feature import (
    REL_NAMES,
    SIM_RELATION_SET,
    STRICT_RELATION_SET,
    build_indexed_cross_graph_edges,
    build_exact_join_witness,
)


CACHE_SCHEMA = "lpwl_final_v1"


class PairData(Data):
    def __init__(self, x_s=None, term_walk_index_s=None, rt_tm_s=None, rt_mb_s=None,
                 x_t=None, term_walk_index_t=None, rt_tm_t=None, rt_mb_t=None,
                 cross_edge_index=None, cross_edge_type=None, cross_edge_weight=None,
                 join_node_s=None, join_slot_s=None,
                 join_node_t=None, join_slot_t=None,
                 join_rel=None, join_weight=None, join_owner=None,
                 literal_mask_s=None, literal_mask_t=None, y=None,
                 pair_weight=None, group_id=None, proof_used=None,
                 raw_example_id=None):
        super().__init__()
        self.x_s = x_s
        self.term_walk_index_s = term_walk_index_s
        self.rt_tm_s = rt_tm_s
        self.rt_mb_s = rt_mb_s
        self.x_t = x_t
        self.term_walk_index_t = term_walk_index_t
        self.rt_tm_t = rt_tm_t
        self.rt_mb_t = rt_mb_t
        self.cross_edge_index = cross_edge_index
        self.cross_edge_type = cross_edge_type
        self.cross_edge_weight = cross_edge_weight
        self.join_node_s = join_node_s
        self.join_slot_s = join_slot_s
        self.join_node_t = join_node_t
        self.join_slot_t = join_slot_t
        self.join_rel = join_rel
        self.join_weight = join_weight
        self.join_owner = join_owner
        self.literal_mask_s = literal_mask_s
        self.literal_mask_t = literal_mask_t
        self.y = y
        self.pair_weight = pair_weight
        self.group_id = group_id
        self.proof_used = proof_used
        self.raw_example_id = raw_example_id

    def __inc__(self, key, value, *args, **kwargs):
        if key == "term_walk_index_s":
            return self.x_s.size(0)
        if key == "term_walk_index_t":
            return self.x_t.size(0)
        if key == "cross_edge_index":
            return torch.tensor([[self.x_s.size(0)], [self.x_t.size(0)]], dtype=torch.long)
        if key == "join_node_s":
            return self.x_s.size(0)
        if key == "join_node_t":
            return self.x_t.size(0)
        if key in {"join_slot_s", "join_slot_t"}:
            return self.join_rel.size(0)
        if key == "join_owner":
            return 1
        if key == "raw_example_id":
            return 0
        return super().__inc__(key, value, *args, **kwargs)

    @property
    def num_nodes(self):
        return self.x_s.size(0) + self.x_t.size(0)

    def __len__(self):
        return 1


class FormulaGraphDataset(InMemoryDataset):
    def __init__(self, root, split_name, statements, node_dict, rename=False,
                 witness_backend="explicit", standardize_apart=True,
                 cache_tag="default", conjecture_statements=None,
                 disabled_relations=(), strict_parsing=True,
                 transform=None, pre_transform=None):
        self.split_name = split_name
        self.statements = statements
        self.conjecture_statements = conjecture_statements or statements
        self.node_dict = node_dict
        self.rename = rename
        if witness_backend not in {"explicit", "exact_join", "none"}:
            raise ValueError(f"unknown witness backend: {witness_backend}")
        self.witness_backend = witness_backend
        self.standardize_apart = standardize_apart
        self.strict_parsing = strict_parsing
        relation_ids = []
        for relation in disabled_relations:
            if isinstance(relation, str):
                if relation not in REL_NAMES:
                    raise ValueError(f"unknown disabled relation: {relation}")
                relation_ids.append(REL_NAMES.index(relation))
            else:
                relation_ids.append(int(relation))
        self.disabled_relations = frozenset(relation_ids)
        disabled_tag = "none" if not relation_ids else "-".join(
            REL_NAMES[index] for index in sorted(set(relation_ids))
        )
        self.cache_tag = re.sub(
            r"[^A-Za-z0-9_.-]+", "_", f"{cache_tag}_{disabled_tag}"
        )
        super().__init__(root, transform, pre_transform)
        try:
            self.data, self.slices = torch.load(
                self.processed_paths[0], weights_only=False
            )
        except TypeError:
            self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_file_names(self):
        return [f"{self.split_name}.json"]

    @property
    def processed_file_names(self):
        if self.witness_backend == "exact_join":
            variable_mode = "std" if self.standardize_apart else "legacyvars"
        else:
            variable_mode = "std" if self.standardize_apart else "legacyvars"
        rename_mode = "rename" if self.rename else "symbols"
        return [
            f"{self.split_name}_{CACHE_SCHEMA}_{self.witness_backend}_"
            f"{variable_mode}_{rename_mode}_{self.cache_tag}.pt"
        ]

    def download(self):
        pass

    def process(self):
        with open(self.raw_paths[0], "r", encoding="utf-8") as handle:
            text = handle.read().strip()
        try:
            problems = json.loads(text)
        except json.JSONDecodeError:
            problems = [json.loads(line) for line in text.splitlines() if line]

        data_list = []
        skipped = 0
        conj2gid = {}
        for raw_example_id, triple in enumerate(problems):
            if isinstance(triple, dict):
                conj_name = triple["conj_name"]
                prem_name = triple["prem_name"]
                label = int(triple["label"])
                pair_weight = float(triple.get("pair_weight", 1.0))
                proof_used = int(triple.get("proof_used", label))
            else:
                conj_name, prem_name, label = triple[:3]
                label = int(label)
                pair_weight = 1.0
                proof_used = label
            try:
                conj_str = self.conjecture_statements[conj_name]
                prem_str = self.statements[prem_name]
                conj_tree = fof_formula_transformer(conj_str)
                prem_tree = fof_formula_transformer(prem_str)
            except Exception:
                skipped += 1
                continue

            conj_graph = Graph(conj_tree, self.rename).graph
            prem_graph = Graph(prem_tree, self.rename).graph

            cx, ci, c_rt_tm, c_rt_mb, c_lit = self.encode(conj_graph)
            px, pi, p_rt_tm, p_rt_mb, p_lit = self.encode(prem_graph)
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
                    conj_graph,
                    prem_graph,
                    standardize_apart=self.standardize_apart,
                )
                residual_keep = torch.tensor(
                    [
                        int(relation) in STRICT_RELATION_SET
                        and int(relation) not in self.disabled_relations
                        for relation in witness["residual_edge_type"].tolist()
                    ],
                    dtype=torch.bool,
                )
                cross_index = witness["residual_edge_index"]
                cross_type = witness["residual_edge_type"]
                cross_weight = witness["residual_edge_weight"]
                cross_index = cross_index[:, residual_keep]
                cross_type = cross_type[residual_keep]
                cross_weight = cross_weight[residual_keep]

                old_join_rel = witness["join_rel"]
                slot_keep = torch.tensor([
                    int(relation) in SIM_RELATION_SET
                    and int(relation) not in self.disabled_relations
                    for relation in old_join_rel.tolist()
                ], dtype=torch.bool)
                old_to_new = torch.full(
                    (old_join_rel.numel(),), -1, dtype=torch.long
                )
                old_to_new[slot_keep] = torch.arange(
                    int(slot_keep.sum()), dtype=torch.long
                )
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
                join_slot_s = old_to_new[witness["join_slot_s"][keep_s]]
                join_node_t = witness["join_node_t"][keep_t]
                join_slot_t = old_to_new[witness["join_slot_t"][keep_t]]
                join_rel = old_join_rel[slot_keep]
                join_weight = witness["join_weight"][slot_keep]
                join_args = {
                    "join_node_s": join_node_s,
                    "join_slot_s": join_slot_s,
                    "join_node_t": join_node_t,
                    "join_slot_t": join_slot_t,
                    "join_rel": join_rel,
                    "join_weight": join_weight,
                    "join_owner": torch.zeros(
                        join_rel.size(0), dtype=torch.long
                    ),
                }
            elif self.witness_backend == "explicit":
                cross_index, cross_type, cross_weight = build_indexed_cross_graph_edges(
                    conj_graph,
                    prem_graph,
                    standardize_apart=self.standardize_apart,
                )
                keep = torch.tensor(
                    [
                        int(relation) not in self.disabled_relations
                        for relation in cross_type.tolist()
                    ],
                    dtype=torch.bool,
                )
                cross_index = cross_index[:, keep]
                cross_type = cross_type[keep]
                cross_weight = cross_weight[keep]
            else:
                cross_index = torch.empty((2, 0), dtype=torch.long)
                cross_type = torch.empty(0, dtype=torch.long)
                cross_weight = torch.empty(0, dtype=torch.float)

            if conj_name not in conj2gid:
                conj2gid[conj_name] = len(conj2gid)
            group_id = conj2gid[conj_name]

            data_list.append(
                PairData(
                    x_s=cx,
                    term_walk_index_s=ci,
                    rt_tm_s=c_rt_tm,
                    rt_mb_s=c_rt_mb,
                    x_t=px,
                    term_walk_index_t=pi,
                    rt_tm_t=p_rt_tm,
                    rt_mb_t=p_rt_mb,
                    cross_edge_index=cross_index,
                    cross_edge_type=cross_type,
                    cross_edge_weight=cross_weight,
                    literal_mask_s=c_lit,
                    literal_mask_t=p_lit,
                    y=torch.tensor([label], dtype=torch.long),
                    pair_weight=torch.tensor([pair_weight], dtype=torch.float),
                    group_id=torch.tensor([group_id], dtype=torch.long),
                    proof_used=torch.tensor([proof_used], dtype=torch.long),
                    raw_example_id=torch.tensor([raw_example_id], dtype=torch.long),
                    **join_args,
                )
            )

        if skipped:
            message = f"[dataset] skipped {skipped} problems due to parse errors"
            if self.strict_parsing:
                raise RuntimeError(
                    message + "; publishable runs require zero skipped pairs"
                )
            print(message)
        torch.save(self.collate(data_list), self.processed_paths[0])

    def encode(self, graph):
        num_nodes = len(graph)
        node2id = {node: idx for idx, node in enumerate(graph)}
        token_ids = []
        twi0, twi1, twi2 = [], [], []
        rt_tm, rt_mb = [], []
        literal_mask = []

        for node in graph:
            token = (
                "VAR"
                if node.kind == NODE_KIND_VARIABLE and "VAR" in self.node_dict
                else node.name
            )
            unknown_index = self.node_dict.get("<UNK>", self.node_dict.get("UNK", 0))
            token_ids.append(self.node_dict.get(token, unknown_index))
            literal_mask.append(1.0 if node.is_literal_root else 0.0)
            for child in node.children:
                if child.children:
                    for grand in child.children:
                        twi0.append(node2id[node])
                        twi1.append(node2id[child])
                        twi2.append(node2id[grand])
                        rt_tm.append(parent_edge_type(node.name))
                        rt_mb.append(parent_edge_type(child.name))
        if not twi0:
            twi0, twi1, twi2 = [0], [0], [0]
            rt_tm, rt_mb = [6], [6]
        idx = torch.tensor([twi0, twi1, twi2], dtype=torch.long)
        return (
            torch.tensor(token_ids, dtype=torch.long),
            idx,
            torch.tensor(rt_tm, dtype=torch.long),
            torch.tensor(rt_mb, dtype=torch.long),
            torch.tensor(literal_mask, dtype=torch.float),
        )
