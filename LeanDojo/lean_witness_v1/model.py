import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_mean, scatter_add, scatter_min
from torch_geometric.nn import global_mean_pool
from torch_geometric.utils import to_dense_batch

from .lean_witness_feature import REL_NAMES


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

    def forward(self, x):
        return self.embedding(x)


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
        self.F_T = nn.ModuleList([MLPBlock(3 * dim + type_dim, dim, batch=True, dropout=dropout) for _ in range(K)])
        self.F_M = nn.ModuleList([MLPBlock(3 * dim, dim, batch=True, dropout=dropout) for _ in range(K)])
        self.F_B = nn.ModuleList([MLPBlock(3 * dim + type_dim, dim, batch=True, dropout=dropout) for _ in range(K)])
        self.F_tr = nn.ModuleList([MLPBlock(dim, dim, batch=True, dropout=dropout) for _ in range(K)])

    def forward(self, x, twi, rt_tm, rt_mb):
        N = x.size(0)
        if twi.numel() == 0:
            return x
        e_tm = self.type_emb(rt_tm)
        e_mb = self.type_emb(rt_mb)
        for i in range(self.K):
            feat = torch.cat([x[twi[0]], x[twi[1]], x[twi[2]]], dim=1)
            feat_T = torch.cat([feat, e_tm], dim=1)
            feat_B = torch.cat([feat, e_mb], dim=1)
            mT = scatter_mean(self.F_T[i](feat_T), twi[0], dim=0, dim_size=N)
            mM = scatter_mean(self.F_M[i](feat), twi[1], dim=0, dim_size=N)
            mB = scatter_mean(self.F_B[i](feat_B), twi[2], dim=0, dim_size=N)
            x = x + self.F_tr[i](mT + mM + mB)
        return x


class LearnableRuleWeight(nn.Module):
    def __init__(self, dim, K=8, dropout=0.0):
        super().__init__()
        self.rules = nn.Parameter(torch.randn(K, dim) * 0.02)
        self.attn = nn.Linear(dim, K)
        self.drop = nn.Dropout(dropout) if dropout > 0 else None

    def forward(self, g):
        attn = F.softmax(self.attn(g), dim=-1)
        out = g + attn @ self.rules
        return self.drop(out) if self.drop is not None else out


class CrossAttention(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.W_q = nn.Linear(dim, dim)
        self.W_k = nn.Linear(dim, dim)
        self.W_v = nn.Linear(dim, dim)
        self.fuse = nn.Sequential(nn.Linear(4 * dim, dim), nn.ReLU(), nn.Dropout(dropout))
        self.dim = dim

    def _half(self, query, key, value, mask_key):
        scores = query @ key.transpose(-1, -2) / math.sqrt(self.dim)
        scores = scores.masked_fill(~mask_key.unsqueeze(1), -1e9)
        return F.softmax(scores, dim=-1) @ value

    def forward(self, h_s, batch_s, h_t, batch_t):
        hs, mask_s = to_dense_batch(h_s, batch_s)
        ht, mask_t = to_dense_batch(h_t, batch_t)
        Qs, Ks, Vs = self.W_q(hs), self.W_k(hs), self.W_v(hs)
        Qt, Kt, Vt = self.W_q(ht), self.W_k(ht), self.W_v(ht)
        hs_att = self._half(Qs, Kt, Vt, mask_t)
        ht_att = self._half(Qt, Ks, Vs, mask_s)
        hs_f = self.fuse(torch.cat([hs, hs_att, hs * hs_att, (hs - hs_att).abs()], dim=-1))
        ht_f = self.fuse(torch.cat([ht, ht_att, ht * ht_att, (ht - ht_att).abs()], dim=-1))
        m_s = mask_s.unsqueeze(-1).float()
        m_t = mask_t.unsqueeze(-1).float()
        g_s = (hs_f * m_s).sum(1) / m_s.sum(1).clamp(min=1.0)
        g_t = (ht_f * m_t).sum(1) / m_t.sum(1).clamp(min=1.0)
        return g_s, g_t


class StructuredUnificationLayer(nn.Module):
    def __init__(self, dim, n_relations, rel_dim=16, dropout=0.1):
        super().__init__()
        self.rel_emb = nn.Embedding(n_relations, rel_dim)
        self.src_proj = nn.Linear(dim, dim, bias=False)
        self.dst_proj = nn.Linear(dim, dim, bias=False)
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * dim + rel_dim + 1, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
        self.node_gate = nn.Linear(2 * dim, 1)
        self.node_update = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.literal_gate = nn.Linear(2 * dim, 1)

    def _propagate(self, h_src, h_dst, edge_index, edge_type, edge_weight, literal_mask_dst):
        src_idx, dst_idx = edge_index
        rel = self.rel_emb(edge_type)
        edge_feat = torch.cat([
            self.src_proj(h_src[src_idx]),
            self.dst_proj(h_dst[dst_idx]),
            rel,
            edge_weight.unsqueeze(-1),
        ], dim=-1)
        msg = self.edge_mlp(edge_feat) * edge_weight.unsqueeze(-1)
        agg = scatter_mean(msg, dst_idx, dim=0, dim_size=h_dst.size(0))
        gate_in = torch.cat([h_dst, agg], dim=-1)
        gate = torch.sigmoid(self.node_gate(gate_in)).squeeze(-1)
        lit_boost = torch.sigmoid(self.literal_gate(gate_in)).squeeze(-1) * literal_mask_dst
        update = self.node_update(gate_in)
        return h_dst + (gate + lit_boost).unsqueeze(-1) * update

    def forward(self, h_s, h_t, cross_edge_index, cross_edge_type, cross_edge_weight,
                literal_mask_s, literal_mask_t):
        valid = cross_edge_weight != 0
        if cross_edge_index.numel() == 0 or not valid.any().item():
            return h_s, h_t
        cross_edge_index = cross_edge_index[:, valid]
        cross_edge_type = cross_edge_type[valid]
        cross_edge_weight = cross_edge_weight[valid]
        h_s2 = self._propagate(
            h_t, h_s,
            torch.stack([cross_edge_index[1], cross_edge_index[0]], dim=0),
            cross_edge_type,
            cross_edge_weight,
            literal_mask_s,
        )
        h_t2 = self._propagate(
            h_s, h_t,
            cross_edge_index,
            cross_edge_type,
            cross_edge_weight,
            literal_mask_t,
        )
        return h_s2, h_t2


class RelationFactorizedProofWitness(nn.Module):
    """Linear-size symbolic interaction through relation-factor slots."""

    def __init__(self, dim, n_relations, rank=32, dropout=0.1,
                 use_relation_gate=True, use_raw_dot=False,
                 bidirectional=True):
        super().__init__()
        self.dim = dim
        self.rank = rank
        self.use_relation_gate = use_relation_gate
        self.use_raw_dot = use_raw_dot
        self.bidirectional = bidirectional
        self.query = nn.Linear(dim, rank, bias=False)
        self.key = nn.Linear(dim, rank, bias=False)
        self.rel_gate = nn.Embedding(n_relations, rank)
        self.value = nn.Linear(dim, dim, bias=False)
        self.node_gate = nn.Linear(2 * dim, 1)
        self.node_update = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def _update_nodes(self, h, node_index, slot_index, slot_message, slot_active):
        active_membership = slot_active[slot_index]
        if not active_membership.any().item():
            return h
        active_nodes = node_index[active_membership]
        active_slots = slot_index[active_membership]
        node_message = scatter_mean(
            slot_message[active_slots],
            active_nodes,
            dim=0,
            dim_size=h.size(0),
        )
        node_active = scatter_add(
            torch.ones_like(active_nodes, dtype=h.dtype),
            active_nodes,
            dim=0,
            dim_size=h.size(0),
        ) > 0
        gate_input = torch.cat([h, node_message], dim=-1)
        gate = torch.sigmoid(self.node_gate(gate_input))
        return h + node_active.unsqueeze(-1) * gate * self.node_update(gate_input)

    def forward(
        self,
        h_s,
        h_t,
        factor_node_s,
        factor_slot_s,
        factor_node_t,
        factor_slot_t,
        factor_rel,
        factor_weight,
        factor_owner,
        literal_mask_s,
        literal_mask_t,
    ):
        num_slots = factor_rel.size(0)
        slot_s = scatter_mean(
            h_s[factor_node_s], factor_slot_s, dim=0, dim_size=num_slots
        )
        slot_t = scatter_mean(
            h_t[factor_node_t], factor_slot_t, dim=0, dim_size=num_slots
        )

        if self.use_raw_dot:
            logits = (slot_s * slot_t).sum(dim=-1) / math.sqrt(self.dim)
        else:
            q = self.query(slot_s)
            k = self.key(slot_t)
            if self.use_relation_gate:
                relation = torch.sigmoid(self.rel_gate(factor_rel))
            else:
                relation = torch.ones_like(q)
            logits = torch.einsum("kr,kr,kr->k", q, k, relation) / math.sqrt(self.rank)
        strength = torch.sigmoid(logits) * factor_weight
        slot_active = factor_weight != 0

        value_s = self.value(slot_s)
        value_t = self.value(slot_t)
        interaction = value_s * value_t
        message_s = strength.unsqueeze(-1) * (value_t + interaction)
        message_t = strength.unsqueeze(-1) * (value_s + interaction)

        h_s2 = self._update_nodes(
            h_s, factor_node_s, factor_slot_s, message_s, slot_active
        )
        if self.bidirectional:
            h_t2 = self._update_nodes(
                h_t, factor_node_t, factor_slot_t, message_t, slot_active
            )
        else:
            h_t2 = h_t

        literal_member_s = literal_mask_s[factor_node_s] > 0
        literal_member_t = literal_mask_t[factor_node_t] > 0
        literal_s = scatter_add(
            literal_member_s.to(h_s.dtype),
            factor_slot_s,
            dim=0,
            dim_size=num_slots,
        ) > 0
        literal_t = scatter_add(
            literal_member_t.to(h_t.dtype),
            factor_slot_t,
            dim=0,
            dim_size=num_slots,
        ) > 0
        literal_strength = strength * (literal_s & literal_t).to(strength.dtype)
        literal_slot_s = scatter_mean(
            h_s[factor_node_s[literal_member_s]],
            factor_slot_s[literal_member_s],
            dim=0,
            dim_size=num_slots,
        )
        literal_slot_t = scatter_mean(
            h_t[factor_node_t[literal_member_t]],
            factor_slot_t[literal_member_t],
            dim=0,
            dim_size=num_slots,
        )
        literal_value_s = self.value(literal_slot_s)
        literal_value_t = self.value(literal_slot_t)
        literal_interaction = literal_value_s * literal_value_t
        batch_size = int(factor_owner.max().item()) + 1
        witness_s = scatter_mean(
            literal_strength.unsqueeze(-1) * (literal_value_s + literal_interaction),
            factor_owner,
            dim=0,
            dim_size=batch_size,
        )
        witness_t = scatter_mean(
            literal_strength.unsqueeze(-1) * (literal_value_t + literal_interaction),
            factor_owner,
            dim=0,
            dim_size=batch_size,
        )
        if not self.bidirectional:
            witness_t = torch.zeros_like(witness_t)
        return h_s2, h_t2, witness_s, witness_t


class LiteralWitnessPool(nn.Module):
    def __init__(self, dim, n_relations, rel_dim=16, dropout=0.1):
        super().__init__()
        self.rel_emb = nn.Embedding(n_relations, rel_dim)
        self.score = nn.Sequential(
            nn.Linear(2 * dim + rel_dim + 1, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )

    def forward(self, h_s, h_t, cross_edge_index, cross_edge_type, cross_edge_weight,
                literal_mask_s, literal_mask_t, batch_s, batch_t):
        src_idx, dst_idx = cross_edge_index
        valid = (literal_mask_s[src_idx] > 0) & (literal_mask_t[dst_idx] > 0)
        if valid.sum() == 0:
            batch_size = int(batch_s.max().item()) + 1
            zero = torch.zeros(batch_size, h_s.size(1), device=h_s.device)
            return zero, zero
        src_idx = src_idx[valid]
        dst_idx = dst_idx[valid]
        edge_type = cross_edge_type[valid]
        edge_weight = cross_edge_weight[valid]
        rel = self.rel_emb(edge_type)
        feat = torch.cat([
            h_s[src_idx],
            h_t[dst_idx],
            rel,
            edge_weight.unsqueeze(-1),
        ], dim=-1)
        alpha = torch.sigmoid(self.score(feat))
        msg_s = alpha * h_s[src_idx]
        msg_t = alpha * h_t[dst_idx]
        pooled_s = scatter_add(msg_s, batch_s[src_idx], dim=0, dim_size=int(batch_s.max().item()) + 1)
        pooled_t = scatter_add(msg_t, batch_t[dst_idx], dim=0, dim_size=int(batch_t.max().item()) + 1)
        return pooled_s, pooled_t


class PremiseSelectionModel(nn.Module):
    def __init__(self, vocab, hidden, layers, n_edge_types=7, n_rules=8,
                 dropout=0.1, use_cross_attn=True, use_edge_type=True,
                 use_node_rule=True, use_rule_w=True, type_dim=16,
                 witness_backend="factorized", factor_rank=32,
                 reuse_encodings=False, disabled_relations=(),
                 factor_use_relation_gate=True,
                 factor_use_raw_dot=False,
                 factor_bidirectional=True):
        super().__init__()
        if witness_backend not in {"none", "explicit", "factorized"}:
            raise ValueError(f"unknown witness backend: {witness_backend}")
        unknown_relations = sorted(set(disabled_relations) - set(REL_NAMES))
        if unknown_relations:
            raise ValueError(f"unknown disabled witness relations: {unknown_relations}")
        self.witness_backend = witness_backend
        self.reuse_encodings = reuse_encodings
        self.use_cross_attn = use_cross_attn
        self.use_edge_type = use_edge_type
        relation_enabled = torch.ones(len(REL_NAMES), dtype=torch.float)
        for relation_name in disabled_relations:
            relation_enabled[REL_NAMES.index(relation_name)] = 0.0
        self.register_buffer("relation_enabled", relation_enabled, persistent=False)
        self.init = Initialization(vocab, hidden)
        self.node_rule = NodeSymbolRule(vocab, hidden) if use_node_rule else None
        edge_types = n_edge_types if use_edge_type else 1
        self.emb = DAGEmbeddingTyped(hidden, layers, n_edge_types=edge_types, type_dim=type_dim, dropout=dropout)
        if witness_backend == "factorized":
            self.factorized_witness = RelationFactorizedProofWitness(
                hidden,
                len(REL_NAMES),
                rank=factor_rank,
                dropout=dropout,
                use_relation_gate=factor_use_relation_gate,
                use_raw_dot=factor_use_raw_dot,
                bidirectional=factor_bidirectional,
            )
            self.align = None
            self.witness = None
        elif witness_backend == "explicit":
            self.factorized_witness = None
            self.align = StructuredUnificationLayer(hidden, len(REL_NAMES), rel_dim=type_dim, dropout=dropout)
            self.witness = LiteralWitnessPool(hidden, len(REL_NAMES), rel_dim=type_dim, dropout=dropout)
        else:
            self.factorized_witness = None
            self.align = None
            self.witness = None
        self.rule_w = LearnableRuleWeight(hidden, K=n_rules, dropout=dropout) if use_rule_w else None
        if use_cross_attn:
            self.cross_attn = CrossAttention(hidden, dropout=dropout)
        cls_in = hidden * 6
        self.cls = nn.Sequential(
            nn.Linear(cls_in, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2),
        )
        self.crit = nn.CrossEntropyLoss()
        self.last_logits = None
        self.corrects = 0

    def _encode(self, x, twi, rt_tm, rt_mb):
        h = self.init(x)
        if self.node_rule is not None:
            h = self.node_rule(x, h)
        if self.use_edge_type:
            h = self.emb(h, twi, rt_tm, rt_mb)
        else:
            zeros = torch.zeros_like(rt_tm)
            h = self.emb(h, twi, zeros, zeros)
        return h

    def _encode_unique(self, x, twi, rt_tm, rt_mb, node_batch, ptr, graph_uid):
        _, inverse = torch.unique(graph_uid.view(-1), sorted=False, return_inverse=True)
        graph_index = torch.arange(graph_uid.numel(), device=x.device)
        representatives = scatter_min(graph_index, inverse, dim=0)[0]

        representative_graph = torch.zeros(
            graph_uid.numel(), dtype=torch.bool, device=x.device
        )
        representative_graph[representatives] = True
        representative_node = representative_graph[node_batch]
        representative_nodes = torch.nonzero(
            representative_node, as_tuple=False
        ).flatten()

        old_to_new = torch.full(
            (x.size(0),), -1, dtype=torch.long, device=x.device
        )
        old_to_new[representative_nodes] = torch.arange(
            representative_nodes.numel(), device=x.device
        )
        walk_mask = representative_graph[node_batch[twi[0]]]
        unique_h = self._encode(
            x[representative_nodes],
            old_to_new[twi[:, walk_mask]],
            rt_tm[walk_mask],
            rt_mb[walk_mask],
        )

        local_node = torch.arange(x.size(0), device=x.device) - ptr[node_batch]
        source_graph = representatives[inverse[node_batch]]
        source_node = ptr[source_graph] + local_node
        return unique_h[old_to_new[source_node]]

    def forward(self, batch):
        if self.reuse_encodings:
            h_s = self._encode_unique(
                batch.x_s,
                batch.term_walk_index_s,
                batch.rt_tm_s,
                batch.rt_mb_s,
                batch.x_s_batch,
                batch.x_s_ptr,
                batch.state_uid,
            )
            h_t = self._encode_unique(
                batch.x_t,
                batch.term_walk_index_t,
                batch.rt_tm_t,
                batch.rt_mb_t,
                batch.x_t_batch,
                batch.x_t_ptr,
                batch.premise_uid,
            )
        else:
            h_s = self._encode(batch.x_s, batch.term_walk_index_s, batch.rt_tm_s, batch.rt_mb_s)
            h_t = self._encode(batch.x_t, batch.term_walk_index_t, batch.rt_tm_t, batch.rt_mb_t)

        if self.witness_backend == "factorized":
            factor_weight = (
                batch.factor_weight
                * self.relation_enabled[batch.factor_rel].to(batch.factor_weight.dtype)
            )
            h_s, h_t, witness_s, witness_t = self.factorized_witness(
                h_s,
                h_t,
                batch.factor_node_s,
                batch.factor_slot_s,
                batch.factor_node_t,
                batch.factor_slot_t,
                batch.factor_rel,
                factor_weight,
                batch.factor_owner,
                batch.literal_mask_s,
                batch.literal_mask_t,
            )
        elif self.witness_backend == "explicit":
            cross_edge_weight = (
                batch.cross_edge_weight
                * self.relation_enabled[batch.cross_edge_type].to(batch.cross_edge_weight.dtype)
            )
            h_s, h_t = self.align(
                h_s,
                h_t,
                batch.cross_edge_index,
                batch.cross_edge_type,
                cross_edge_weight,
                batch.literal_mask_s,
                batch.literal_mask_t,
            )

        if self.use_cross_attn:
            g_s, g_t = self.cross_attn(h_s, batch.x_s_batch, h_t, batch.x_t_batch)
        else:
            g_s = global_mean_pool(h_s, batch.x_s_batch)
            g_t = global_mean_pool(h_t, batch.x_t_batch)

        if self.witness_backend == "explicit":
            witness_s, witness_t = self.witness(
                h_s, h_t,
                batch.cross_edge_index,
                batch.cross_edge_type,
                cross_edge_weight,
                batch.literal_mask_s,
                batch.literal_mask_t,
                batch.x_s_batch,
                batch.x_t_batch,
            )
        elif self.witness_backend == "none":
            batch_size = int(batch.y.numel())
            witness_s = torch.zeros(batch_size, h_s.size(1), device=h_s.device, dtype=h_s.dtype)
            witness_t = torch.zeros_like(witness_s)

        if self.rule_w is not None:
            g_s = self.rule_w(g_s)
            g_t = self.rule_w(g_t)

        z = torch.cat([
            g_s,
            g_t,
            witness_s,
            witness_t,
            g_s * g_t,
            (g_s - g_t).abs(),
        ], dim=-1)
        logits = self.cls(z)
        self.last_logits = logits
        return self.crit(logits, batch.y)
