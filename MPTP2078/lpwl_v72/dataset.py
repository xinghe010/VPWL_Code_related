import json
import os

import torch
from torch_geometric.data import InMemoryDataset, Data

from .formula_parser import fof_formula_transformer
from .graph import Graph, NODE_KIND_VARIABLE, parent_edge_type
from .unification_feature import build_cross_graph_edges, REL_NAMES


class PairData(Data):
    def __init__(self, x_s=None, term_walk_index_s=None, rt_tm_s=None, rt_mb_s=None,
                 x_t=None, term_walk_index_t=None, rt_tm_t=None, rt_mb_t=None,
                 cross_edge_index=None, cross_edge_type=None, cross_edge_weight=None,
                 literal_mask_s=None, literal_mask_t=None, y=None):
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
        self.literal_mask_s = literal_mask_s
        self.literal_mask_t = literal_mask_t
        self.y = y

    def __inc__(self, key, value, *args, **kwargs):
        if key == "term_walk_index_s":
            return self.x_s.size(0)
        if key == "term_walk_index_t":
            return self.x_t.size(0)
        if key == "cross_edge_index":
            return torch.tensor([[self.x_s.size(0)], [self.x_t.size(0)]], dtype=torch.long)
        return super().__inc__(key, value, *args, **kwargs)

    @property
    def num_nodes(self):
        return self.x_s.size(0) + self.x_t.size(0)

    def __len__(self):
        return 1


class FormulaGraphDataset(InMemoryDataset):
    def __init__(self, root, split_name, statements, node_dict, rename=False,
                 cache_tag="lpwl_v72_frozen", strict_parse=True,
                 variable_policy="legacy_index0",
                 transform=None, pre_transform=None):
        self.split_name = split_name
        self.statements = statements
        self.node_dict = node_dict
        self.rename = rename
        self.cache_tag = cache_tag
        self.strict_parse = strict_parse
        self.variable_policy = variable_policy
        if self.variable_policy not in {"legacy_index0", "shared_var_embedding"}:
            raise ValueError(f"unsupported variable policy: {self.variable_policy}")
        if self.variable_policy == "shared_var_embedding" and "VAR" not in node_dict:
            raise ValueError("shared_var_embedding requires a VAR token in node_dict")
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
        return [f"{self.split_name}_{self.cache_tag}.pt"]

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
        skipped = []
        for sample_index, triple in enumerate(problems):
            conj_name, prem_name, label = triple
            try:
                conj_str = self.statements[conj_name]
                prem_str = self.statements[prem_name]
                conj_tree = fof_formula_transformer(conj_str)
                prem_tree = fof_formula_transformer(prem_str)
            except Exception as error:
                skipped.append({
                    "sample_index": sample_index,
                    "conjecture": conj_name,
                    "premise": prem_name,
                    "error": repr(error),
                })
                continue

            conj_graph = Graph(conj_tree, self.rename).graph
            prem_graph = Graph(prem_tree, self.rename).graph

            cx, ci, c_rt_tm, c_rt_mb, c_lit = self.encode(conj_graph)
            px, pi, p_rt_tm, p_rt_mb, p_lit = self.encode(prem_graph)
            cross_index, cross_type, cross_weight = build_cross_graph_edges(conj_graph, prem_graph)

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
                )
            )

        if skipped and self.strict_parse:
            preview = "\n".join(str(item) for item in skipped[:5])
            raise RuntimeError(
                f"{self.split_name}: {len(skipped)} samples failed parsing; "
                f"strict protocol forbids silent skips. First failures:\n{preview}"
            )
        if skipped:
            print(f"[dataset] skipped {len(skipped)} problems due to parse errors")
        # The collated MPTP2078 training cache exceeds 4 GiB. On Windows,
        # PyTorch's ZIP64 writer can leave an unreadable central directory for
        # files of this size, so use the legacy stream format and publish the
        # cache atomically only after serialization succeeds.
        output_path = self.processed_paths[0]
        temporary_path = output_path + ".tmp"
        torch.save(
            self.collate(data_list),
            temporary_path,
            pickle_protocol=4,
            _use_new_zipfile_serialization=False,
        )
        os.replace(temporary_path, output_path)

    def encode(self, graph):
        num_nodes = len(graph)
        node2id = {node: idx for idx, node in enumerate(graph)}
        x = torch.zeros(num_nodes, len(self.node_dict))
        twi0, twi1, twi2 = [], [], []
        rt_tm, rt_mb = [], []
        literal_mask = []

        for node in graph:
            if (
                self.variable_policy == "shared_var_embedding"
                and node.kind == NODE_KIND_VARIABLE
            ):
                token_index = self.node_dict["VAR"]
            else:
                token_index = self.node_dict.get(node.name, 0)
            x[node2id[node]][token_index] = 1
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
            x,
            idx,
            torch.tensor(rt_tm, dtype=torch.long),
            torch.tensor(rt_mb, dtype=torch.long),
            torch.tensor(literal_mask, dtype=torch.float),
        )
