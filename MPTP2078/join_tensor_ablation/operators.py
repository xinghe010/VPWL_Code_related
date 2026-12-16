import torch
import torch.nn as nn
from torch_scatter import scatter_add

from lpwl_v72.model import StructuredUnificationLayer

from .compression import SIMILARITY_RELATIONS


def _safe_normalize(numerator, denominator):
    return numerator / denominator.clamp(min=1e-12).unsqueeze(-1)


class ExactSimilarityMessage(nn.Module):
    """One semantic operator with explicit and exact factorized backends."""

    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.transforms = nn.ModuleDict(
            {
                str(relation): nn.Linear(dim, dim, bias=False)
                for relation in SIMILARITY_RELATIONS
            }
        )
        self.node_gate = nn.Linear(2 * dim, 1)
        self.node_update = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def _explicit_half(
        self, h_src, h_dst, edge_index, edge_type, edge_weight
    ):
        result = h_dst.new_zeros(h_dst.shape)
        if edge_index.numel() == 0:
            return result
        src_index, dst_index = edge_index
        for relation in SIMILARITY_RELATIONS:
            mask = edge_type == relation
            if not bool(mask.any()):
                continue
            selected_src = src_index[mask]
            selected_dst = dst_index[mask]
            selected_weight = edge_weight[mask]
            message = self.transforms[str(relation)](h_src[selected_src])
            numerator = scatter_add(
                message * selected_weight.unsqueeze(-1),
                selected_dst,
                dim=0,
                dim_size=h_dst.size(0),
            )
            denominator = scatter_add(
                selected_weight,
                selected_dst,
                dim=0,
                dim_size=h_dst.size(0),
            )
            result = result + _safe_normalize(numerator, denominator)
        return result

    def _join_half(
        self,
        h_src,
        h_dst,
        src_index,
        src_slot,
        dst_index,
        dst_slot,
        slot_rel,
        slot_weight,
    ):
        result = h_dst.new_zeros(h_dst.shape)
        num_slots = int(slot_rel.numel())
        if num_slots == 0:
            return result
        for relation in SIMILARITY_RELATIONS:
            source_mask = slot_rel[src_slot] == relation
            destination_mask = slot_rel[dst_slot] == relation
            if not bool(source_mask.any()) or not bool(destination_mask.any()):
                continue
            selected_src = src_index[source_mask]
            selected_src_slot = src_slot[source_mask]
            source_weight = slot_weight[selected_src_slot]
            transformed = self.transforms[str(relation)](h_src[selected_src])
            slot_numerator = scatter_add(
                transformed * source_weight.unsqueeze(-1),
                selected_src_slot,
                dim=0,
                dim_size=num_slots,
            )
            slot_denominator = scatter_add(
                source_weight,
                selected_src_slot,
                dim=0,
                dim_size=num_slots,
            )

            selected_dst = dst_index[destination_mask]
            selected_dst_slot = dst_slot[destination_mask]
            node_numerator = scatter_add(
                slot_numerator[selected_dst_slot],
                selected_dst,
                dim=0,
                dim_size=h_dst.size(0),
            )
            node_denominator = scatter_add(
                slot_denominator[selected_dst_slot],
                selected_dst,
                dim=0,
                dim_size=h_dst.size(0),
            )
            result = result + _safe_normalize(
                node_numerator, node_denominator
            )
        return result

    def _update(self, hidden, aggregate):
        features = torch.cat([hidden, aggregate], dim=-1)
        gate = torch.sigmoid(self.node_gate(features))
        return hidden + gate * self.node_update(features)

    def forward(self, h_s, h_t, batch, backend):
        if backend == "explicit":
            aggregate_t = self._explicit_half(
                h_s,
                h_t,
                batch.sim_edge_index,
                batch.sim_edge_type,
                batch.sim_edge_weight,
            )
            reverse_index = torch.stack(
                [batch.sim_edge_index[1], batch.sim_edge_index[0]], dim=0
            )
            aggregate_s = self._explicit_half(
                h_t,
                h_s,
                reverse_index,
                batch.sim_edge_type,
                batch.sim_edge_weight,
            )
        elif backend == "exact_join":
            aggregate_t = self._join_half(
                h_s,
                h_t,
                batch.sim_src_index,
                batch.sim_src_slot,
                batch.sim_dst_index,
                batch.sim_dst_slot,
                batch.sim_slot_rel,
                batch.sim_slot_weight,
            )
            aggregate_s = self._join_half(
                h_t,
                h_s,
                batch.sim_dst_index,
                batch.sim_dst_slot,
                batch.sim_src_index,
                batch.sim_src_slot,
                batch.sim_slot_rel,
                batch.sim_slot_weight,
            )
        else:
            raise ValueError(f"unsupported similarity backend: {backend}")
        return self._update(h_s, aggregate_s), self._update(h_t, aggregate_t)


class HybridProofWitnessAlignment(nn.Module):
    """Explicit nonlinear strict witnesses plus exact similarity messages."""

    def __init__(self, dim, n_relations, rel_dim=16, dropout=0.1):
        super().__init__()
        self.strict = StructuredUnificationLayer(
            dim, n_relations, rel_dim=rel_dim, dropout=dropout
        )
        self.similarity = ExactSimilarityMessage(dim, dropout=dropout)
        self.fusion = nn.Sequential(
            nn.Linear(3 * dim, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, h_s, h_t, batch, backend):
        strict_s, strict_t = self.strict(
            h_s,
            h_t,
            batch.strict_edge_index,
            batch.strict_edge_type,
            batch.strict_edge_weight,
            batch.literal_mask_s,
            batch.literal_mask_t,
        )
        similarity_s, similarity_t = self.similarity(
            h_s, h_t, batch, backend
        )
        strict_delta_s = strict_s - h_s
        strict_delta_t = strict_t - h_t
        similarity_delta_s = similarity_s - h_s
        similarity_delta_t = similarity_t - h_t
        output_s = h_s + self.fusion(
            torch.cat([h_s, strict_delta_s, similarity_delta_s], dim=-1)
        )
        output_t = h_t + self.fusion(
            torch.cat([h_t, strict_delta_t, similarity_delta_t], dim=-1)
        )
        return output_s, output_t

