import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import Dataset

from lpwl_v72.dataset import PairData
from lpwl_v72.unification_feature import (
    REL_COMPLEMENT,
    REL_EXACT,
    REL_SAME_FUNC,
    REL_SAME_PRED,
    REL_SAME_SCOPE,
    REL_UNIFIABLE,
)


SIMILARITY_RELATIONS = (
    REL_EXACT,
    REL_SAME_PRED,
    REL_SAME_FUNC,
    REL_SAME_SCOPE,
)
STRICT_RELATIONS = (REL_UNIFIABLE, REL_COMPLEMENT)
CACHE_VERSION = 2


def _empty_edge_index():
    return torch.empty((2, 0), dtype=torch.long)


def _empty_long():
    return torch.empty((0,), dtype=torch.long)


def _empty_float():
    return torch.empty((0,), dtype=torch.float)


class TensorPairData(PairData):
    """PairData with explicit strict edges and factorized similarity slots."""

    def __init__(
        self,
        *,
        x_s=None,
        term_walk_index_s=None,
        rt_tm_s=None,
        rt_mb_s=None,
        x_t=None,
        term_walk_index_t=None,
        rt_tm_t=None,
        rt_mb_t=None,
        strict_edge_index=None,
        strict_edge_type=None,
        strict_edge_weight=None,
        sim_edge_index=None,
        sim_edge_type=None,
        sim_edge_weight=None,
        sim_src_index=None,
        sim_src_slot=None,
        sim_dst_index=None,
        sim_dst_slot=None,
        sim_slot_rel=None,
        sim_slot_weight=None,
        literal_mask_s=None,
        literal_mask_t=None,
        pair_index=None,
        y=None,
    ):
        super().__init__(
            x_s=x_s,
            term_walk_index_s=term_walk_index_s,
            rt_tm_s=rt_tm_s,
            rt_mb_s=rt_mb_s,
            x_t=x_t,
            term_walk_index_t=term_walk_index_t,
            rt_tm_t=rt_tm_t,
            rt_mb_t=rt_mb_t,
            cross_edge_index=_empty_edge_index(),
            cross_edge_type=_empty_long(),
            cross_edge_weight=_empty_float(),
            literal_mask_s=literal_mask_s,
            literal_mask_t=literal_mask_t,
            y=y,
        )
        self.strict_edge_index = strict_edge_index
        self.strict_edge_type = strict_edge_type
        self.strict_edge_weight = strict_edge_weight
        self.sim_edge_index = sim_edge_index
        self.sim_edge_type = sim_edge_type
        self.sim_edge_weight = sim_edge_weight
        self.sim_src_index = sim_src_index
        self.sim_src_slot = sim_src_slot
        self.sim_dst_index = sim_dst_index
        self.sim_dst_slot = sim_dst_slot
        self.sim_slot_rel = sim_slot_rel
        self.sim_slot_weight = sim_slot_weight
        self.pair_index = pair_index

    def __inc__(self, key, value, *args, **kwargs):
        if key in {"strict_edge_index", "sim_edge_index"}:
            return torch.tensor(
                [[self.x_s.size(0)], [self.x_t.size(0)]], dtype=torch.long
            )
        if key == "sim_src_index":
            return self.x_s.size(0)
        if key == "sim_dst_index":
            return self.x_t.size(0)
        if key in {"sim_src_slot", "sim_dst_slot"}:
            return int(self.sim_slot_rel.numel())
        if key == "pair_index":
            return 0
        return super().__inc__(key, value, *args, **kwargs)


def _select_edges(data, relation_ids):
    edge_type = data.cross_edge_type.detach().cpu().long()
    edge_weight = data.cross_edge_weight.detach().cpu().float()
    mask = torch.zeros_like(edge_type, dtype=torch.bool)
    for relation in relation_ids:
        mask |= edge_type == relation
    mask &= edge_weight != 0
    return (
        data.cross_edge_index.detach().cpu().long()[:, mask].contiguous(),
        edge_type[mask].contiguous(),
        edge_weight[mask].contiguous(),
    )


def _factor_relation(edge_index, edge_weight, relation):
    """Factor a bipartite relation into an exact union of biclique slots."""
    triple_list = [
        (int(src), int(dst), float(weight))
        for src, dst, weight in zip(
            edge_index[0].tolist(),
            edge_index[1].tolist(),
            edge_weight.tolist(),
        )
    ]
    triples = set(triple_list)
    if len(triples) != len(triple_list):
        raise RuntimeError(
            f"relation {relation} contains duplicate explicit edges; "
            "exact set factorization would change multiplicity"
        )
    neighbors = defaultdict(list)
    for src, dst, weight in sorted(triples):
        neighbors[src].append((dst, weight))

    grouped_sources = defaultdict(list)
    singleton_edges = []
    for src, signature_values in neighbors.items():
        signature = tuple(sorted(signature_values))
        weights = {weight for _, weight in signature}
        if len(weights) == 1:
            grouped_sources[(signature, next(iter(weights)))].append(src)
        else:
            singleton_edges.extend(
                (src, dst, weight) for dst, weight in signature
            )

    slots = []
    for (signature, weight), sources in sorted(
        grouped_sources.items(), key=lambda item: item[0]
    ):
        destinations = sorted(dst for dst, _ in signature)
        slots.append((sorted(sources), destinations, relation, float(weight)))
    for src, dst, weight in sorted(singleton_edges):
        slots.append(([src], [dst], relation, float(weight)))

    reconstructed = set()
    for sources, destinations, _, weight in slots:
        reconstructed.update(
            (src, dst, float(weight))
            for src in sources
            for dst in destinations
        )
    if reconstructed != triples:
        missing = list(triples - reconstructed)[:5]
        extra = list(reconstructed - triples)[:5]
        raise RuntimeError(
            f"relation {relation} factorization mismatch: "
            f"missing={missing} extra={extra}"
        )
    return slots


def compress_pair(data):
    _, strict_type, _ = _select_edges(data, STRICT_RELATIONS)
    sim_index, sim_type, sim_weight = _select_edges(
        data, SIMILARITY_RELATIONS
    )

    all_slots = []
    relation_stats = {}
    for relation in SIMILARITY_RELATIONS:
        mask = sim_type == relation
        slots = _factor_relation(
            sim_index[:, mask], sim_weight[mask], relation
        )
        all_slots.extend(slots)
        relation_stats[str(relation)] = {
            "edges": int(mask.sum().item()),
            "slots": len(slots),
            "memberships": int(
                sum(len(src) + len(dst) for src, dst, _, _ in slots)
            ),
        }

    src_index = []
    src_slot = []
    dst_index = []
    dst_slot = []
    slot_rel = []
    slot_weight = []
    for slot, (sources, destinations, relation, weight) in enumerate(all_slots):
        src_index.extend(sources)
        src_slot.extend([slot] * len(sources))
        dst_index.extend(destinations)
        dst_slot.extend([slot] * len(destinations))
        slot_rel.append(relation)
        slot_weight.append(weight)

    factorized = {
        "sim_src_index": torch.tensor(src_index, dtype=torch.long),
        "sim_src_slot": torch.tensor(src_slot, dtype=torch.long),
        "sim_dst_index": torch.tensor(dst_index, dtype=torch.long),
        "sim_dst_slot": torch.tensor(dst_slot, dtype=torch.long),
        "sim_slot_rel": torch.tensor(slot_rel, dtype=torch.long),
        "sim_slot_weight": torch.tensor(slot_weight, dtype=torch.float),
        "stats": {
            "strict_edges": int(strict_type.numel()),
            "similarity_edges": int(sim_type.numel()),
            "slots": len(all_slots),
            "memberships": len(src_index) + len(dst_index),
            "relations": relation_stats,
        },
    }
    factorized["stats"]["explicit_bytes"] = (
        _tensor_bytes(sim_index)
        + _tensor_bytes(sim_type)
        + _tensor_bytes(sim_weight)
    )
    factorized["stats"]["exact_join_bytes"] = _record_storage(
        factorized, "exact_join"
    )
    return factorized


def _tensor_bytes(tensor):
    return int(tensor.numel() * tensor.element_size())


def _record_storage(record, backend):
    if backend == "exact_join":
        names = (
            "sim_src_index",
            "sim_src_slot",
            "sim_dst_index",
            "sim_dst_slot",
            "sim_slot_rel",
            "sim_slot_weight",
        )
    else:
        raise ValueError(
            "only exact_join tensors are persisted in the sidecar cache"
        )
    return sum(_tensor_bytes(record[name]) for name in names)


def _cache_identity(base_dataset, split, source_id):
    payload = {
        "version": CACHE_VERSION,
        "split": split,
        "source_id": source_id,
        "samples": len(base_dataset),
        "similarity_relations": SIMILARITY_RELATIONS,
        "strict_relations": STRICT_RELATIONS,
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return payload, hashlib.sha256(encoded).hexdigest()[:16]


def build_or_load_compression_cache(
    base_dataset, *, split, cache_dir, source_id
):
    identity, digest = _cache_identity(base_dataset, split, source_id)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{split}_join_tensor_{digest}.pt"
    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        if payload.get("identity") != identity:
            raise RuntimeError(f"stale compression cache: {cache_path}")
        print(f"[tensor-cache] loaded {cache_path}", flush=True)
        return payload, str(cache_path)

    records = []
    totals = {
        "samples": 0,
        "strict_edges": 0,
        "similarity_edges": 0,
        "slots": 0,
        "memberships": 0,
        "explicit_bytes": 0,
        "exact_join_bytes": 0,
        "relations": {
            str(relation): {"edges": 0, "slots": 0, "memberships": 0}
            for relation in SIMILARITY_RELATIONS
        },
    }
    for index in range(len(base_dataset)):
        record = compress_pair(base_dataset.get(index))
        records.append(record)
        totals["samples"] += 1
        for name in ("strict_edges", "similarity_edges", "slots", "memberships"):
            totals[name] += record["stats"][name]
        totals["explicit_bytes"] += record["stats"]["explicit_bytes"]
        totals["exact_join_bytes"] += record["stats"]["exact_join_bytes"]
        for relation, values in record["stats"]["relations"].items():
            for name, value in values.items():
                totals["relations"][relation][name] += value
        if (index + 1) % 2000 == 0 or index + 1 == len(base_dataset):
            print(
                f"[tensor-cache] {split} {index + 1}/{len(base_dataset)}",
                flush=True,
            )

    totals["storage_compression_ratio"] = (
        totals["explicit_bytes"] / max(1, totals["exact_join_bytes"])
    )
    payload = {
        "identity": identity,
        "records": records,
        "totals": totals,
    }
    temporary = str(cache_path) + ".tmp"
    torch.save(
        payload,
        temporary,
        pickle_protocol=4,
        _use_new_zipfile_serialization=False,
    )
    os.replace(temporary, cache_path)
    print(f"[tensor-cache] wrote {cache_path}", flush=True)
    return payload, str(cache_path)


def _clone_base_fields(data):
    return {
        "x_s": data.x_s,
        "term_walk_index_s": data.term_walk_index_s,
        "rt_tm_s": data.rt_tm_s,
        "rt_mb_s": data.rt_mb_s,
        "x_t": data.x_t,
        "term_walk_index_t": data.term_walk_index_t,
        "rt_tm_t": data.rt_tm_t,
        "rt_mb_t": data.rt_mb_t,
        "literal_mask_s": data.literal_mask_s,
        "literal_mask_t": data.literal_mask_t,
        "y": data.y,
    }


class TensorizedDataset(Dataset):
    def __init__(self, base_dataset, records, backend):
        if backend not in {"explicit", "exact_join"}:
            raise ValueError(f"unsupported backend: {backend}")
        if len(base_dataset) != len(records):
            raise ValueError("base dataset and compression cache differ in length")
        self.base_dataset = base_dataset
        self.records = records
        self.backend = backend

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, index):
        base = self.base_dataset.get(int(index))
        record = self.records[int(index)]
        fields = _clone_base_fields(base)
        strict_edge_index, strict_edge_type, strict_edge_weight = _select_edges(
            base, STRICT_RELATIONS
        )
        if self.backend == "explicit":
            sim_edge_index, sim_edge_type, sim_edge_weight = _select_edges(
                base, SIMILARITY_RELATIONS
            )
            sim_src_index = _empty_long()
            sim_src_slot = _empty_long()
            sim_dst_index = _empty_long()
            sim_dst_slot = _empty_long()
            sim_slot_rel = _empty_long()
            sim_slot_weight = _empty_float()
        else:
            sim_edge_index = _empty_edge_index()
            sim_edge_type = _empty_long()
            sim_edge_weight = _empty_float()
            sim_src_index = record["sim_src_index"]
            sim_src_slot = record["sim_src_slot"]
            sim_dst_index = record["sim_dst_index"]
            sim_dst_slot = record["sim_dst_slot"]
            sim_slot_rel = record["sim_slot_rel"]
            sim_slot_weight = record["sim_slot_weight"]
        return TensorPairData(
            **fields,
            strict_edge_index=strict_edge_index,
            strict_edge_type=strict_edge_type,
            strict_edge_weight=strict_edge_weight,
            sim_edge_index=sim_edge_index,
            sim_edge_type=sim_edge_type,
            sim_edge_weight=sim_edge_weight,
            sim_src_index=sim_src_index,
            sim_src_slot=sim_src_slot,
            sim_dst_index=sim_dst_index,
            sim_dst_slot=sim_dst_slot,
            sim_slot_rel=sim_slot_rel,
            sim_slot_weight=sim_slot_weight,
            pair_index=torch.tensor([int(index)], dtype=torch.long),
        )


def tensor_payload_bytes(batch):
    total = 0
    for _, value in batch:
        if torch.is_tensor(value):
            total += _tensor_bytes(value)
    return total
