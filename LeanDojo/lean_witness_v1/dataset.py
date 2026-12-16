import json
import random
from collections import OrderedDict

import torch
from torch.utils.data import Dataset, Sampler
from torch_geometric.data import Data

from .graph import Graph, parent_edge_type
from .lean_witness_feature import build_cross_graph_edges, build_cross_graph_factors


class PairData(Data):
    def __init__(self, x_s=None, term_walk_index_s=None, rt_tm_s=None, rt_mb_s=None,
                 x_t=None, term_walk_index_t=None, rt_tm_t=None, rt_mb_t=None,
                 cross_edge_index=None, cross_edge_type=None, cross_edge_weight=None,
                 factor_node_s=None, factor_slot_s=None,
                 factor_node_t=None, factor_slot_t=None,
                 factor_rel=None, factor_weight=None, factor_owner=None,
                 literal_mask_s=None, literal_mask_t=None, y=None,
                 pair_weight=None, group_id=None, proof_used=None,
                 state_uid=None, premise_uid=None):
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
        self.factor_node_s = factor_node_s
        self.factor_slot_s = factor_slot_s
        self.factor_node_t = factor_node_t
        self.factor_slot_t = factor_slot_t
        self.factor_rel = factor_rel
        self.factor_weight = factor_weight
        self.factor_owner = factor_owner
        self.literal_mask_s = literal_mask_s
        self.literal_mask_t = literal_mask_t
        self.y = y
        self.pair_weight = pair_weight
        self.group_id = group_id
        self.proof_used = proof_used
        self.state_uid = state_uid
        self.premise_uid = premise_uid

    def __inc__(self, key, value, *args, **kwargs):
        if key == "term_walk_index_s":
            return self.x_s.size(0)
        if key == "term_walk_index_t":
            return self.x_t.size(0)
        if key == "cross_edge_index":
            return torch.tensor([[self.x_s.size(0)], [self.x_t.size(0)]], dtype=torch.long)
        if key == "factor_node_s":
            return self.x_s.size(0)
        if key == "factor_node_t":
            return self.x_t.size(0)
        if key in {"factor_slot_s", "factor_slot_t"}:
            return self.factor_rel.size(0)
        if key == "factor_owner":
            return 1
        return super().__inc__(key, value, *args, **kwargs)

    @property
    def num_nodes(self):
        return self.x_s.size(0) + self.x_t.size(0)


class LeanTexts(OrderedDict):
    def __init__(self, path):
        super().__init__()
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        for key, value in payload.items():
            self[key] = value


class GroupBatchSampler(Sampler):
    """Pack complete proof-state groups without splitting them across batches."""

    def __init__(self, dataset, max_examples, shuffle=True, seed=42):
        if max_examples <= 0:
            raise ValueError("max_examples must be positive")
        self.max_examples = int(max_examples)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0
        grouped = OrderedDict()
        for index, example in enumerate(dataset.examples):
            grouped.setdefault(int(example["group_id"]), []).append(index)
        self.groups = list(grouped.values())
        if not self.groups:
            raise ValueError(f"no proof-state groups found in split {dataset.split_name}")

    def __iter__(self):
        groups = list(self.groups)
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(groups)
        self.epoch += 1
        batch = []
        for group in groups:
            if batch and len(batch) + len(group) > self.max_examples:
                yield batch
                batch = []
            batch.extend(group)
            if len(batch) >= self.max_examples:
                yield batch
                batch = []
        if batch:
            yield batch

    def __len__(self):
        batches = 0
        current = 0
        for group in self.groups:
            if current and current + len(group) > self.max_examples:
                batches += 1
                current = 0
            current += len(group)
            if current >= self.max_examples:
                batches += 1
                current = 0
        return batches + int(current > 0)


class LeanStatePremiseDataset(Dataset):
    def __init__(self, root, split_name, texts, node_dict, rename=False,
                 witness_backend="factorized", graph_cache_size=20000):
        self.root = root
        self.split_name = split_name
        self.texts = texts
        self.node_dict = node_dict
        self.rename = rename
        if witness_backend not in {"none", "explicit", "factorized"}:
            raise ValueError(f"unknown witness backend: {witness_backend}")
        self.witness_backend = witness_backend
        with open(f"{root}/raw/{split_name}.json", "r", encoding="utf-8") as handle:
            self.examples = json.load(handle)
        if not self.examples:
            raise ValueError(f"empty raw premise split: {root}/raw/{split_name}.json")
        self.state_uids = {
            name: idx
            for idx, name in enumerate(sorted({ex["state_name"] for ex in self.examples}))
        }
        self.premise_uids = {
            name: idx
            for idx, name in enumerate(sorted({ex["prem_name"] for ex in self.examples}))
        }
        self.graph_cache = OrderedDict()
        self.graph_cache_size = int(graph_cache_size)

    def __len__(self):
        return len(self.examples)

    def _encode_graph(self, key, text, kind):
        cache_key = (kind, key)
        if cache_key in self.graph_cache:
            self.graph_cache.move_to_end(cache_key)
            return self.graph_cache[cache_key]
        graph = Graph(text, kind=kind, rename=self.rename).graph
        num_nodes = len(graph)
        node2id = {node: idx for idx, node in enumerate(graph)}
        token_ids = []
        twi0, twi1, twi2 = [], [], []
        rt_tm, rt_mb = [], []
        literal_mask = []

        for node in graph:
            token_ids.append(self.node_dict.get(node.name, 0))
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
            rt_tm, rt_mb = [5], [5]
        encoded = {
            "graph": graph,
            "x": torch.tensor(token_ids, dtype=torch.long),
            "twi": torch.tensor([twi0, twi1, twi2], dtype=torch.long),
            "rt_tm": torch.tensor(rt_tm, dtype=torch.long),
            "rt_mb": torch.tensor(rt_mb, dtype=torch.long),
            "literal_mask": torch.tensor(literal_mask, dtype=torch.float),
        }
        self.graph_cache[cache_key] = encoded
        if self.graph_cache_size > 0:
            while len(self.graph_cache) > self.graph_cache_size:
                self.graph_cache.popitem(last=False)
        return encoded

    def __getitem__(self, idx):
        ex = self.examples[idx]
        state_text = self.texts[ex["state_name"]]
        premise_text = self.texts[ex["prem_name"]]
        state_enc = self._encode_graph(ex["state_name"], state_text, "state")
        premise_enc = self._encode_graph(ex["prem_name"], premise_text, "premise")
        factor_args = {}
        if self.witness_backend == "factorized":
            factors = build_cross_graph_factors(state_enc["graph"], premise_enc["graph"])
            factor_args = {
                "factor_node_s": factors[0],
                "factor_slot_s": factors[1],
                "factor_node_t": factors[2],
                "factor_slot_t": factors[3],
                "factor_rel": factors[4],
                "factor_weight": factors[5],
                "factor_owner": torch.zeros(factors[4].size(0), dtype=torch.long),
            }
            cross_index = torch.empty((2, 0), dtype=torch.long)
            cross_type = torch.empty(0, dtype=torch.long)
            cross_weight = torch.empty(0, dtype=torch.float)
        elif self.witness_backend == "explicit":
            cross_index, cross_type, cross_weight = build_cross_graph_edges(
                state_enc["graph"], premise_enc["graph"]
            )
        else:
            cross_index = torch.empty((2, 0), dtype=torch.long)
            cross_type = torch.empty(0, dtype=torch.long)
            cross_weight = torch.empty(0, dtype=torch.float)
        return PairData(
            x_s=state_enc["x"],
            term_walk_index_s=state_enc["twi"],
            rt_tm_s=state_enc["rt_tm"],
            rt_mb_s=state_enc["rt_mb"],
            x_t=premise_enc["x"],
            term_walk_index_t=premise_enc["twi"],
            rt_tm_t=premise_enc["rt_tm"],
            rt_mb_t=premise_enc["rt_mb"],
            cross_edge_index=cross_index,
            cross_edge_type=cross_type,
            cross_edge_weight=cross_weight,
            literal_mask_s=state_enc["literal_mask"],
            literal_mask_t=premise_enc["literal_mask"],
            y=torch.tensor([int(ex["label"])], dtype=torch.long),
            pair_weight=torch.tensor([float(ex.get("pair_weight", 1.0))], dtype=torch.float),
            group_id=torch.tensor([int(ex["group_id"])], dtype=torch.long),
            proof_used=torch.tensor([int(ex.get("proof_used", ex["label"]))], dtype=torch.long),
            state_uid=torch.tensor([self.state_uids[ex["state_name"]]], dtype=torch.long),
            premise_uid=torch.tensor([self.premise_uids[ex["prem_name"]]], dtype=torch.long),
            **factor_args,
        )
