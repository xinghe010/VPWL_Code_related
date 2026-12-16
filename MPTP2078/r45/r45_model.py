"""Independent reference implementation of the VPWL readout, not a legacy checkpoint loader."""
import math
from collections import defaultdict
import torch
from torch import nn
from r45_compiler import REL_NAMES, STRICT_IDS, WEIGHTS, compile_pair

STRUCT_IDS = (0, 1, 2, 5)


def symbol(node):
    return "<VAR>" if node.kind == 0 else node.name


def record_features(record):
    trace = record["certificate"]["trace"]
    meta = record["metadata"]
    return [len(meta["source_path"]), len(meta["premise_path"]),
            sum(event[0] == "bind" for event in trace),
            sum(event[0] == "decompose" for event in trace),
            math.log1p(len(record["certificate"]["substitution"])), math.log1p(len(trace))]


def pack(pairs, vocabulary, device, masked=()):
    """Compile disjoint graph batches. Relation masks remove messages and readout counts."""
    nodes, graph_ids, syntax = [], [], []
    strict, feature, groups = defaultdict(list), defaultdict(list), defaultdict(list)
    counts = []
    for pair_id, (left, right) in enumerate(pairs):
        batch = compile_pair(left, right, keep_records=True)
        q_offset, p_offset = len(nodes), len(nodes) + len(left)
        for side, graph in enumerate((left, right)):
            offset = len(nodes)
            for node in graph:
                nodes.append((vocabulary.get(symbol(node), 0), node.kind, node.polarity + 1))
                graph_ids.append(2 * pair_id + side)
                for pos, child in enumerate(node.children):
                    syntax.append((offset + node.id, offset + child.id, pos))
        row = [0] * len(STRICT_IDS)
        for record in batch["records"]:
            rel = REL_NAMES.index(record["relation"])
            if rel not in masked:
                strict[rel].append((q_offset + record["source_node"], p_offset + record["target_node"]))
                feature[rel].append(record_features(record))
                row[STRICT_IDS.index(rel)] += 1
        counts.append(row)
        for rel, q, p in batch["groups"]:
            if rel not in masked:
                groups[rel].append(([i + q_offset for i in q], [j + p_offset for j in p]))

    def indices(values):
        return torch.tensor(values, dtype=torch.long, device=device)

    def memberships(entries, side):
        return indices([(i, k) for k, entry in enumerate(entries) for i in entry[side]]).T

    return dict(nodes=indices(nodes).T, graphs=indices(graph_ids), syntax=indices(syntax).reshape(-1, 3).T,
                strict={k: (indices(v).T, torch.tensor(feature[k], dtype=torch.float32, device=device))
                        for k, v in strict.items()},
                groups={k: (memberships(v, 0), memberships(v, 1), len(v)) for k, v in groups.items()},
                counts=torch.tensor(counts, device=device, dtype=torch.float32))


def reduce_mean(values, index, size):
    total = values.new_zeros(size, values.size(1)).index_add_(0, index, values)
    degree = values.new_zeros(size).index_add_(0, index, values.new_ones(len(index)))
    return total / degree.clamp_min(1).unsqueeze(1)


class EncoderLayer(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.order = nn.Linear(1, width)
        self.combine = nn.Sequential(nn.Linear(3 * width, width), nn.GELU(), nn.Dropout(dropout))
        self.norm = nn.LayerNorm(width)

    def forward(self, states, syntax):
        parent, child, order = syntax
        position = torch.sigmoid(self.order(torch.log1p(order.float()).unsqueeze(1)))
        up = reduce_mean(states[child] * position, parent, len(states))
        down = reduce_mean(states[parent] * position, child, len(states))
        return self.norm(states + self.combine(torch.cat([states, up, down], dim=1)))


class StrictValue(nn.Module):
    def __init__(self, width, type_dim):
        super().__init__()
        self.sender = nn.Linear(width, width, bias=False)
        self.receiver = nn.Linear(width, width, bias=False)
        self.mlp = nn.Sequential(nn.Linear(4 * width + type_dim + 6, width), nn.GELU(),
                                 nn.Linear(width, width))

    def forward(self, h, endpoints, features, embedding):
        i, j = endpoints
        source = h[torch.cat([j, i])]
        target = h[torch.cat([i, j])]
        return self.mlp(torch.cat([self.sender(source), self.receiver(target), source * target,
                                   (target - source).abs(), embedding.expand(len(source), -1),
                                   features.repeat(2, 1)], dim=1))


class GroupValue(nn.Module):
    def __init__(self, width, rank):
        super().__init__()
        self.query = nn.Linear(width, rank, bias=False)
        self.premise = nn.Linear(width, rank, bias=False)
        self.scale = nn.Parameter(torch.ones(rank))
        self.bias = nn.Parameter(torch.zeros(()))
        self.value = nn.Linear(width, width, bias=False)

    def forward(self, h, left, right, count, prior):
        q = reduce_mean(h[left[0]], left[1], count)
        p = reduce_mean(h[right[0]], right[1], count)
        scores = (self.query(q) * self.scale * self.premise(p)).sum(1) / math.sqrt(len(self.scale))
        gate = prior * torch.sigmoid(scores + self.bias).unsqueeze(1)
        return torch.cat([(gate * self.value(p))[left[1]], (gate * self.value(q))[right[1]]])


class PathAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.types = nn.Embedding(len(REL_NAMES), width)
        self.bias = nn.Embedding(len(REL_NAMES), 1)

    def forward(self, h, messages):
        if not messages:
            return torch.zeros_like(h), torch.zeros(len(h), dtype=torch.bool, device=h.device)
        indices, values, types = zip(*messages)
        index, value, relation = torch.cat(indices), torch.cat(values), torch.cat(types)
        keys = self.key(value) + self.types(relation)
        scores = (self.query(h)[index] * keys).sum(1) / math.sqrt(h.size(1))
        scores = scores + self.bias(relation).flatten()
        max_score = h.new_full((len(h),), -torch.inf)
        max_score.scatter_reduce_(0, index, scores.detach(), reduce="amax")
        mass = (scores - max_score[index]).exp()
        denominator = h.new_zeros(len(h)).index_add_(0, index, mass)
        weights = (mass / denominator[index]).unsqueeze(1)
        return torch.zeros_like(h).index_add_(0, index, value * weights), denominator > 0


class VPWL(nn.Module):
    def __init__(self, width, rank, type_dim):
        super().__init__()
        self.types = nn.Embedding(len(REL_NAMES), type_dim)
        self.strict = nn.ModuleDict({str(k): StrictValue(width, type_dim) for k in STRICT_IDS})
        self.structural = nn.ModuleDict({str(k): GroupValue(width, rank) for k in STRUCT_IDS})
        self.strict_attention = PathAttention(width)
        self.struct_attention = PathAttention(width)
        self.paths = nn.Linear(width, 2)
        self.gate = nn.Linear(2 * width, width)
        self.update = nn.Sequential(nn.Linear(4 * width, width), nn.GELU(), nn.Linear(width, width))

    def forward(self, h, batch):
        witnesses, matches = [], []
        for rel, (endpoints, features) in batch["strict"].items():
            value = self.strict[str(rel)](h, endpoints, features, self.types.weight[rel])
            idx = endpoints.flatten()
            witnesses.append((idx, value, torch.full_like(idx, rel)))
        for rel, (left, right, count) in batch["groups"].items():
            value = self.structural[str(rel)](h, left, right, count, WEIGHTS[rel])
            idx = torch.cat([left[0], right[0]])
            matches.append((idx, value, torch.full_like(idx, rel)))
        strict, has_strict = self.strict_attention(h, witnesses)
        struct, has_struct = self.struct_attention(h, matches)
        available = torch.stack([has_strict, has_struct], dim=1)
        logits = self.paths(h).masked_fill(~available, torch.finfo(h.dtype).min)
        weights = logits.softmax(1) * available
        message = strict * weights[:, :1] + struct * weights[:, 1:]
        gate = torch.sigmoid(self.gate(torch.cat([h, message], dim=1)))
        delta = self.update(torch.cat([h, message, h * message, (h - message).abs()], dim=1))
        return h + available.any(1, keepdim=True) * gate * delta, strict, struct


class R45Model(nn.Module):
    def __init__(self, vocab_size, width=256, layers=3, rank=32, type_dim=16, dropout=0.1):
        super().__init__()
        self.tokens = nn.Embedding(vocab_size, width)
        self.kinds = nn.Embedding(7, width)
        self.signs = nn.Embedding(3, width)
        self.encoder = nn.ModuleList(EncoderLayer(width, dropout) for _ in range(layers))
        self.layer = VPWL(width, rank, type_dim)
        self.head = nn.Sequential(nn.Linear(6 * width + 2 * len(STRICT_IDS), width),
                                  nn.GELU(), nn.Dropout(dropout), nn.Linear(width, 2))

    def forward(self, batch):
        token, kind, sign = batch["nodes"]
        h = self.tokens(token) + self.kinds(kind) + self.signs(sign)
        for layer in self.encoder:
            h = layer(h, batch["syntax"])
        h, strict, struct = self.layer(h, batch)
        counts, graph = batch["counts"], batch["graphs"]
        pooled = reduce_mean(h, graph, 2 * len(counts))
        q, p = pooled[::2], pooled[1::2]
        z = torch.cat([q, p, q * p, (q - p).abs(),
                       reduce_mean(strict, graph // 2, len(counts)),
                       reduce_mean(struct, graph // 2, len(counts)),
                       (counts > 0).float(), counts.log1p()], dim=1)
        return self.head(z)
