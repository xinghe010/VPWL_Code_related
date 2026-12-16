"""Neural components that consume admitted LPWL relation payloads.

The neural layer estimates relation utility. It does not create or validate a
symbolic certificate; that admission boundary precedes this module.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_add, scatter_max, scatter_mean
from torch_geometric.nn import global_mean_pool

from .unification_feature import (
    REL_NAMES,
    SIM_RELATIONS,
    STRICT_RELATIONS,
)


class MLPBlock(nn.Module):
    def __init__(self, in_ch, out_ch, activation=F.relu, bias=True,
                 batch=False, dropout=0.0):
        super().__init__()
        self.activation = activation
        self.lin = nn.Linear(in_ch, out_ch, bias=bias)
        self.bn = nn.BatchNorm1d(out_ch) if batch else None
        self.drop = nn.Dropout(dropout) if dropout > 0 else None
        if activation == F.relu:
            nn.init.kaiming_normal_(self.lin.weight, nonlinearity="relu")
        else:
            nn.init.xavier_normal_(self.lin.weight)
        if bias:
            nn.init.zeros_(self.lin.bias)

    def forward(self, x):
        x = self.lin(x)
        if self.bn is not None and x.size(0) > 1:
            x = self.bn(x)
        if self.drop is not None:
            x = self.drop(x)
        return self.activation(x)


class Initialization(nn.Module):
    def __init__(self, vocab, dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab, dim)
        nn.init.xavier_normal_(self.embedding.weight)

    def forward(self, token_ids):
        return self.embedding(token_ids)


class NodeSymbolRule(nn.Module):
    def __init__(self, vocab, dim, scale=0.1):
        super().__init__()
        self.bias = nn.Embedding(vocab, dim)
        nn.init.zeros_(self.bias.weight)
        self.scale = scale

    def forward(self, token_ids, h):
        return h + self.scale * self.bias(token_ids)


class DAGEmbeddingTyped(nn.Module):
    def __init__(self, dim, K, n_edge_types=7, type_dim=16, dropout=0.1):
        super().__init__()
        self.K = K
        self.type_emb = nn.Embedding(n_edge_types, type_dim)
        self.F_T = nn.ModuleList([
            MLPBlock(3 * dim + type_dim, dim, batch=True, dropout=dropout)
            for _ in range(K)
        ])
        self.F_M = nn.ModuleList([
            MLPBlock(3 * dim, dim, batch=True, dropout=dropout)
            for _ in range(K)
        ])
        self.F_B = nn.ModuleList([
            MLPBlock(3 * dim + type_dim, dim, batch=True, dropout=dropout)
            for _ in range(K)
        ])
        self.F_tr = nn.ModuleList([
            MLPBlock(dim, dim, batch=True, dropout=dropout)
            for _ in range(K)
        ])

    def forward(self, x, twi, rt_tm, rt_mb):
        num_nodes = x.size(0)
        if twi.numel() == 0:
            return x
        e_tm = self.type_emb(rt_tm)
        e_mb = self.type_emb(rt_mb)
        for layer in range(self.K):
            feat = torch.cat([x[twi[0]], x[twi[1]], x[twi[2]]], dim=1)
            m_top = scatter_mean(
                self.F_T[layer](torch.cat([feat, e_tm], dim=1)),
                twi[0], dim=0, dim_size=num_nodes,
            )
            m_mid = scatter_mean(
                self.F_M[layer](feat), twi[1], dim=0, dim_size=num_nodes
            )
            m_bottom = scatter_mean(
                self.F_B[layer](torch.cat([feat, e_mb], dim=1)),
                twi[2], dim=0, dim_size=num_nodes,
            )
            x = x + self.F_tr[layer](m_top + m_mid + m_bottom)
        return x


class LearnableRuleWeight(nn.Module):
    def __init__(self, dim, K=8, dropout=0.0):
        super().__init__()
        self.rules = nn.Parameter(torch.randn(K, dim) * 0.02)
        self.attn = nn.Linear(dim, K)
        self.drop = nn.Dropout(dropout) if dropout > 0 else None

    def forward(self, g):
        out = g + F.softmax(self.attn(g), dim=-1) @ self.rules
        return self.drop(out) if self.drop is not None else out


def _masked_softmax(scores, mask, dim=-1):
    masked = scores.masked_fill(~mask, -1e9)
    weights = F.softmax(masked, dim=dim) * mask.to(scores.dtype)
    return weights / weights.sum(dim=dim, keepdim=True).clamp(min=1e-12)


def _batched_relation_linear(h, relation_ids, weights):
    if h.numel() == 0:
        return h
    selected = weights[relation_ids]
    return torch.bmm(h.unsqueeze(1), selected.transpose(1, 2)).squeeze(1)


class HybridProofWitnessLayer(nn.Module):
    """Strict endpoint messages plus exact similarity Join-Tensor messages.

    Similarity channels are first aggregated exactly per relation. Attention is
    then applied over those relation channels, so it remains relation-constrained
    and does not create an all-node-pairs attention matrix.
    """

    def __init__(self, dim, n_relations, rel_dim=16, dropout=0.1,
                 use_attention=True, audit=False):
        super().__init__()
        self.dim = dim
        self.n_relations = n_relations
        self.use_attention = use_attention
        self.audit = audit
        self.strict_rel_emb = nn.Embedding(n_relations, rel_dim)
        self.strict_src = nn.Linear(dim, dim, bias=False)
        self.strict_dst = nn.Linear(dim, dim, bias=False)
        self.strict_mlp = nn.Sequential(
            nn.Linear(2 * dim + rel_dim + 1, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

        self.sim_weight = nn.Parameter(torch.empty(n_relations, dim, dim))
        nn.init.xavier_uniform_(self.sim_weight)

        self.query_proj = nn.Linear(dim, dim, bias=False)
        self.message_key = nn.Linear(dim, dim, bias=False)
        self.relation_bias = nn.Embedding(n_relations, 1)
        nn.init.zeros_(self.relation_bias.weight)
        self.family_gate = nn.Linear(3 * dim, 2)

        self.node_gate = nn.Linear(2 * dim, 1)
        self.literal_gate = nn.Linear(2 * dim, 1)
        self.node_update = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.last_audit = {}

    def _strict_channels(self, h_src, h_dst, edge_index, edge_type, edge_weight):
        channels = h_dst.new_zeros((h_dst.size(0), self.n_relations, self.dim))
        degrees = h_dst.new_zeros((h_dst.size(0), self.n_relations))
        if edge_index.numel() == 0:
            return channels, degrees
        strict_mask = torch.zeros_like(edge_type, dtype=torch.bool)
        for relation in STRICT_RELATIONS:
            strict_mask |= edge_type == relation
        if not bool(strict_mask.any()):
            return channels, degrees
        src = edge_index[0, strict_mask]
        dst = edge_index[1, strict_mask]
        relation = edge_type[strict_mask]
        weight = edge_weight[strict_mask]
        edge_features = torch.cat([
            self.strict_src(h_src[src]),
            self.strict_dst(h_dst[dst]),
            self.strict_rel_emb(relation),
            weight.unsqueeze(-1),
        ], dim=-1)
        messages = self.strict_mlp(edge_features) * weight.unsqueeze(-1)
        flat_index = dst * self.n_relations + relation
        sums = scatter_add(
            messages, flat_index, dim=0,
            dim_size=h_dst.size(0) * self.n_relations,
        ).view(h_dst.size(0), self.n_relations, self.dim)
        counts = scatter_add(
            torch.ones_like(weight), flat_index, dim=0,
            dim_size=h_dst.size(0) * self.n_relations,
        ).view(h_dst.size(0), self.n_relations)
        return sums / counts.clamp(min=1.0).unsqueeze(-1), counts

    def _explicit_similarity_channels(
        self, h_src, h_dst, edge_index, edge_type, edge_weight
    ):
        channels = h_dst.new_zeros((h_dst.size(0), self.n_relations, self.dim))
        degrees = h_dst.new_zeros((h_dst.size(0), self.n_relations))
        if edge_index.numel() == 0:
            return channels, degrees
        sim_mask = torch.zeros_like(edge_type, dtype=torch.bool)
        for relation in SIM_RELATIONS:
            sim_mask |= edge_type == relation
        if not bool(sim_mask.any()):
            return channels, degrees
        src = edge_index[0, sim_mask]
        dst = edge_index[1, sim_mask]
        relation = edge_type[sim_mask]
        weight = edge_weight[sim_mask]
        messages = _batched_relation_linear(
            h_src[src], relation, self.sim_weight
        ) * weight.unsqueeze(-1)
        flat_index = dst * self.n_relations + relation
        sums = scatter_add(
            messages, flat_index, dim=0,
            dim_size=h_dst.size(0) * self.n_relations,
        ).view(h_dst.size(0), self.n_relations, self.dim)
        counts = scatter_add(
            torch.ones_like(weight), flat_index, dim=0,
            dim_size=h_dst.size(0) * self.n_relations,
        ).view(h_dst.size(0), self.n_relations)
        return sums / counts.clamp(min=1.0).unsqueeze(-1), counts

    def _join_similarity_channels(
        self,
        h_src,
        h_dst,
        source_node,
        source_slot,
        target_node,
        target_slot,
        join_rel,
        join_weight,
    ):
        channels = h_dst.new_zeros((h_dst.size(0), self.n_relations, self.dim))
        degrees = h_dst.new_zeros((h_dst.size(0), self.n_relations))
        num_slots = join_rel.size(0)
        if num_slots == 0 or source_node.numel() == 0 or target_node.numel() == 0:
            return channels, degrees

        source_rel = join_rel[source_slot]
        source_values = _batched_relation_linear(
            h_src[source_node], source_rel, self.sim_weight
        )
        slot_sum = scatter_add(
            source_values, source_slot, dim=0, dim_size=num_slots
        )
        slot_count = scatter_add(
            torch.ones_like(source_slot, dtype=h_src.dtype),
            source_slot, dim=0, dim_size=num_slots,
        )
        target_rel = join_rel[target_slot]
        flat_index = target_node * self.n_relations + target_rel
        weighted_slot_sum = (
            slot_sum[target_slot] * join_weight[target_slot].unsqueeze(-1)
        )
        sums = scatter_add(
            weighted_slot_sum, flat_index, dim=0,
            dim_size=h_dst.size(0) * self.n_relations,
        ).view(h_dst.size(0), self.n_relations, self.dim)
        counts = scatter_add(
            slot_count[target_slot], flat_index, dim=0,
            dim_size=h_dst.size(0) * self.n_relations,
        ).view(h_dst.size(0), self.n_relations)
        return sums / counts.clamp(min=1.0).unsqueeze(-1), counts

    def _family_summary(self, h, channels, degrees, relation_ids):
        selected = torch.tensor(relation_ids, device=h.device, dtype=torch.long)
        messages = channels.index_select(1, selected)
        mask = degrees.index_select(1, selected) > 0
        if self.use_attention:
            query = self.query_proj(h).unsqueeze(1)
            keys = self.message_key(messages)
            scores = (query * keys).sum(-1) / math.sqrt(self.dim)
            scores = scores + self.relation_bias(selected).view(1, -1)
            weights = _masked_softmax(scores, mask, dim=1)
        else:
            weights = mask.to(h.dtype)
            weights = weights / weights.sum(1, keepdim=True).clamp(min=1.0)
        return (weights.unsqueeze(-1) * messages).sum(1), weights, mask.any(1)

    def _update(self, h, strict_summary, sim_summary, strict_active,
                sim_active, literal_mask):
        if self.use_attention:
            family_scores = self.family_gate(
                torch.cat([h, strict_summary, sim_summary], dim=-1)
            )
            family_mask = torch.stack([strict_active, sim_active], dim=1)
            family_weights = _masked_softmax(family_scores, family_mask, dim=1)
        else:
            family_mask = torch.stack([strict_active, sim_active], dim=1)
            family_weights = family_mask.to(h.dtype)
            family_weights = family_weights / family_weights.sum(
                1, keepdim=True
            ).clamp(min=1.0)
        message = (
            family_weights[:, 0:1] * strict_summary
            + family_weights[:, 1:2] * sim_summary
        )
        gate_input = torch.cat([h, message], dim=-1)
        gate = torch.sigmoid(self.node_gate(gate_input)).squeeze(-1)
        literal_boost = (
            torch.sigmoid(self.literal_gate(gate_input)).squeeze(-1)
            * literal_mask
        )
        update = self.node_update(gate_input)
        active = (strict_active | sim_active).to(h.dtype)
        updated = h + (
            (gate + literal_boost) * active
        ).unsqueeze(-1) * update
        return updated, family_weights

    def _one_direction(
        self,
        h_src,
        h_dst,
        strict_edge_index,
        strict_edge_type,
        strict_edge_weight,
        *,
        backend,
        explicit_edge_index=None,
        explicit_edge_type=None,
        explicit_edge_weight=None,
        source_node=None,
        source_slot=None,
        target_node=None,
        target_slot=None,
        join_rel=None,
        join_weight=None,
        literal_mask=None,
    ):
        strict_channels, strict_degrees = self._strict_channels(
            h_src, h_dst, strict_edge_index, strict_edge_type, strict_edge_weight
        )
        if backend == "exact_join":
            sim_channels, sim_degrees = self._join_similarity_channels(
                h_src, h_dst,
                source_node, source_slot, target_node, target_slot,
                join_rel, join_weight,
            )
        elif backend == "explicit":
            sim_channels, sim_degrees = self._explicit_similarity_channels(
                h_src, h_dst,
                explicit_edge_index, explicit_edge_type, explicit_edge_weight,
            )
        else:
            sim_channels = h_dst.new_zeros(
                (h_dst.size(0), self.n_relations, self.dim)
            )
            sim_degrees = h_dst.new_zeros(
                (h_dst.size(0), self.n_relations)
            )

        strict_summary, strict_attn, strict_active = self._family_summary(
            h_dst, strict_channels, strict_degrees, STRICT_RELATIONS
        )
        sim_summary, sim_attn, sim_active = self._family_summary(
            h_dst, sim_channels, sim_degrees, SIM_RELATIONS
        )
        updated, family_attn = self._update(
            h_dst, strict_summary, sim_summary,
            strict_active, sim_active, literal_mask,
        )
        return updated, {
            "degrees": strict_degrees + sim_degrees,
            "strict_attention": strict_attn,
            "similarity_attention": sim_attn,
            "family_attention": family_attn,
        }

    def forward(
        self,
        h_s,
        h_t,
        cross_edge_index,
        cross_edge_type,
        cross_edge_weight,
        literal_mask_s,
        literal_mask_t,
        *,
        backend,
        join_node_s=None,
        join_slot_s=None,
        join_node_t=None,
        join_slot_t=None,
        join_rel=None,
        join_weight=None,
    ):
        if backend not in {"exact_join", "explicit", "none"}:
            raise ValueError(f"unknown witness backend: {backend}")

        strict_mask = torch.zeros_like(cross_edge_type, dtype=torch.bool)
        for relation in STRICT_RELATIONS:
            strict_mask |= cross_edge_type == relation
        strict_index = cross_edge_index[:, strict_mask]
        strict_type = cross_edge_type[strict_mask]
        strict_weight = cross_edge_weight[strict_mask]
        reverse_strict = torch.stack(
            [strict_index[1], strict_index[0]], dim=0
        ) if strict_index.numel() else strict_index
        reverse_all = torch.stack(
            [cross_edge_index[1], cross_edge_index[0]], dim=0
        ) if cross_edge_index.numel() else cross_edge_index

        h_t2, aux_t = self._one_direction(
            h_s, h_t, strict_index, strict_type, strict_weight,
            backend=backend,
            explicit_edge_index=cross_edge_index,
            explicit_edge_type=cross_edge_type,
            explicit_edge_weight=cross_edge_weight,
            source_node=join_node_s,
            source_slot=join_slot_s,
            target_node=join_node_t,
            target_slot=join_slot_t,
            join_rel=join_rel,
            join_weight=join_weight,
            literal_mask=literal_mask_t,
        )
        h_s2, aux_s = self._one_direction(
            h_t, h_s, reverse_strict, strict_type, strict_weight,
            backend=backend,
            explicit_edge_index=reverse_all,
            explicit_edge_type=cross_edge_type,
            explicit_edge_weight=cross_edge_weight,
            source_node=join_node_t,
            source_slot=join_slot_t,
            target_node=join_node_s,
            target_slot=join_slot_s,
            join_rel=join_rel,
            join_weight=join_weight,
            literal_mask=literal_mask_s,
        )

        if self.audit:
            implicit_edges = 0
            memberships = 0
            slots = 0
            if backend == "exact_join" and join_rel is not None:
                slots = int(join_rel.numel())
                memberships = int(join_node_s.numel() + join_node_t.numel())
                if slots:
                    count_s = torch.bincount(join_slot_s, minlength=slots)
                    count_t = torch.bincount(join_slot_t, minlength=slots)
                    implicit_edges = int((count_s * count_t).sum().item())
            self.last_audit = {
                "backend": backend,
                "similarity_slots": slots,
                "similarity_memberships": memberships,
                "implicit_similarity_edges": implicit_edges,
                "strict_edges": int(strict_type.numel()),
            }
        return h_s2, h_t2, aux_s, aux_t


class LiteralWitnessPool(nn.Module):
    """Pool literal nodes while conditioning scores on cross-graph contact."""

    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(dim + 2, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )

    def _pool(self, h, literal_mask, batch, degrees):
        batch_size = int(batch.max().item()) + 1 if batch.numel() else 0
        valid = literal_mask > 0
        if not bool(valid.any()):
            return h.new_zeros((batch_size, h.size(1)))
        strict_contact = degrees[:, list(STRICT_RELATIONS)].sum(1)
        sim_contact = degrees[:, list(SIM_RELATIONS)].sum(1)
        features = torch.cat([
            h,
            torch.log1p(strict_contact).unsqueeze(-1),
            torch.log1p(sim_contact).unsqueeze(-1),
        ], dim=-1)
        scores = self.score(features).squeeze(-1)[valid]
        group = batch[valid]
        maxima, _ = scatter_max(scores, group, dim=0, dim_size=batch_size)
        exp_scores = torch.exp(scores - maxima[group])
        denominator = scatter_add(
            exp_scores, group, dim=0, dim_size=batch_size
        ).clamp(min=1e-12)
        alpha = exp_scores / denominator[group]
        return scatter_add(
            alpha.unsqueeze(-1) * h[valid],
            group, dim=0, dim_size=batch_size,
        )

    def forward(self, h_s, h_t, literal_mask_s, literal_mask_t,
                batch_s, batch_t, aux_s, aux_t):
        return (
            self._pool(h_s, literal_mask_s, batch_s, aux_s["degrees"]),
            self._pool(h_t, literal_mask_t, batch_t, aux_t["degrees"]),
        )


class PremiseSelectionModel(nn.Module):
    def __init__(self, vocab, hidden, layers, n_edge_types=7, n_rules=8,
                 dropout=0.1, use_cross_attn=True, use_edge_type=True,
                 use_node_rule=True, use_rule_w=True, type_dim=16,
                 witness_backend="exact_join", audit_join=False,
                 use_literal_pool=True):
        super().__init__()
        if witness_backend not in {"exact_join", "explicit", "none"}:
            raise ValueError(f"unknown witness backend: {witness_backend}")
        self.witness_backend = witness_backend
        self.use_relation_attention = use_cross_attn
        self.use_edge_type = use_edge_type
        self.use_literal_pool = use_literal_pool
        self.init = Initialization(vocab, hidden)
        self.node_rule = NodeSymbolRule(vocab, hidden) if use_node_rule else None
        edge_types = n_edge_types if use_edge_type else 1
        self.emb = DAGEmbeddingTyped(
            hidden, layers, n_edge_types=edge_types,
            type_dim=type_dim, dropout=dropout,
        )
        self.align = HybridProofWitnessLayer(
            hidden,
            len(REL_NAMES),
            rel_dim=type_dim,
            dropout=dropout,
            use_attention=use_cross_attn,
            audit=audit_join,
        )
        self.witness = LiteralWitnessPool(hidden, dropout=dropout)
        self.rule_w = (
            LearnableRuleWeight(hidden, K=n_rules, dropout=dropout)
            if use_rule_w else None
        )
        self.stats_proj = nn.Sequential(
            nn.Linear(2 * len(REL_NAMES), hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.cls = nn.Sequential(
            nn.Linear(hidden * 7, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2),
        )
        self.crit = nn.CrossEntropyLoss()
        self.last_logits = None
        self.corrects = 0
        self.last_relation_aux = None

    def _encode(self, token_ids, twi, rt_tm, rt_mb):
        h = self.init(token_ids)
        if self.node_rule is not None:
            h = self.node_rule(token_ids, h)
        if self.use_edge_type:
            return self.emb(h, twi, rt_tm, rt_mb)
        zeros = torch.zeros_like(rt_tm)
        return self.emb(h, twi, zeros, zeros)

    def _relation_stats(self, aux_s, aux_t, batch_s, batch_t, batch_size):
        counts_s = scatter_add(
            aux_s["degrees"], batch_s, dim=0, dim_size=batch_size
        )
        counts_t = scatter_add(
            aux_t["degrees"], batch_t, dim=0, dim_size=batch_size
        )
        counts = 0.5 * (counts_s + counts_t)
        deterministic = torch.cat([
            (counts > 0).to(counts.dtype),
            torch.log1p(counts),
        ], dim=-1)
        return self.stats_proj(deterministic)

    def forward(self, batch):
        h_s = self._encode(
            batch.x_s, batch.term_walk_index_s, batch.rt_tm_s, batch.rt_mb_s
        )
        h_t = self._encode(
            batch.x_t, batch.term_walk_index_t, batch.rt_tm_t, batch.rt_mb_t
        )

        join_kwargs = {}
        if self.witness_backend == "exact_join":
            join_kwargs = {
                "join_node_s": batch.join_node_s,
                "join_slot_s": batch.join_slot_s,
                "join_node_t": batch.join_node_t,
                "join_slot_t": batch.join_slot_t,
                "join_rel": batch.join_rel,
                "join_weight": batch.join_weight,
            }
        h_s, h_t, aux_s, aux_t = self.align(
            h_s,
            h_t,
            batch.cross_edge_index,
            batch.cross_edge_type,
            batch.cross_edge_weight,
            batch.literal_mask_s,
            batch.literal_mask_t,
            backend=self.witness_backend,
            **join_kwargs,
        )
        self.last_relation_aux = (aux_s, aux_t)

        g_s = global_mean_pool(h_s, batch.x_s_batch)
        g_t = global_mean_pool(h_t, batch.x_t_batch)
        if self.use_literal_pool:
            witness_s, witness_t = self.witness(
                h_s, h_t,
                batch.literal_mask_s, batch.literal_mask_t,
                batch.x_s_batch, batch.x_t_batch,
                aux_s, aux_t,
            )
        else:
            witness_s = torch.zeros_like(g_s)
            witness_t = torch.zeros_like(g_t)
        if self.rule_w is not None:
            g_s = self.rule_w(g_s)
            g_t = self.rule_w(g_t)

        batch_size = int(batch.y.size(0))
        stats = self._relation_stats(
            aux_s, aux_t,
            batch.x_s_batch, batch.x_t_batch,
            batch_size,
        )
        pair_vector = torch.cat([
            g_s,
            g_t,
            witness_s,
            witness_t,
            g_s * g_t,
            (g_s - g_t).abs(),
            stats,
        ], dim=-1)
        logits = self.cls(pair_vector)
        self.last_logits = logits
        prediction = logits.argmax(dim=1)
        self.corrects = int((prediction == batch.y).sum().item())
        return self.crit(logits, batch.y)


# Compatibility aliases for older utility imports. Both explicit and join
# execution are selected by the backend argument of HybridProofWitnessLayer.
ExactJoinTensorLayer = HybridProofWitnessLayer
StructuredUnificationLayer = HybridProofWitnessLayer
