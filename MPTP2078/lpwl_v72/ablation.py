"""Input-side ablations for the frozen V7-2 model.

The four method files protected by FROZEN_METHOD_SHA256.json are deliberately
untouched.  These transforms only filter already-constructed cross-formula
edges for controlled experiments.
"""

import torch
import torch.nn as nn

from .unification_feature import (
    REL_COMPLEMENT,
    REL_EXACT,
    REL_SAME_FUNC,
    REL_SAME_PRED,
    REL_SAME_SCOPE,
    REL_UNIFIABLE,
)


ABLATION_NAMES = (
    "full",
    "no_cross_attention",
    "no_edge_type",
    "no_node_rule",
    "no_rule_weight",
    "no_structured_alignment",
    "no_literal_pool",
    "proof_witness_only",
    "similarity_only",
    "no_cross_graph",
)


def model_options(ablation):
    if ablation not in ABLATION_NAMES:
        raise ValueError(f"unknown ablation: {ablation}")
    return {
        "use_cross_attn": ablation != "no_cross_attention",
        "use_edge_type": ablation != "no_edge_type",
        "use_node_rule": ablation != "no_node_rule",
        "use_rule_w": ablation != "no_rule_weight",
    }


def _filter_transform(ablation):
    if ablation == "full":
        return None

    if ablation == "proof_witness_only":
        keep = {REL_UNIFIABLE, REL_COMPLEMENT}
    elif ablation == "similarity_only":
        keep = {
            REL_EXACT,
            REL_SAME_PRED,
            REL_SAME_FUNC,
            REL_SAME_SCOPE,
        }
    elif ablation == "no_cross_graph":
        keep = set()
    else:
        # Architecture-only ablations retain the exact same symbolic input.
        return None

    def transform(data):
        result = data.clone()
        if keep:
            mask = torch.zeros_like(result.cross_edge_type, dtype=torch.bool)
            for relation in keep:
                mask |= result.cross_edge_type == relation
            result.cross_edge_index = result.cross_edge_index[:, mask]
            result.cross_edge_type = result.cross_edge_type[mask]
            result.cross_edge_weight = result.cross_edge_weight[mask]
        else:
            result.cross_edge_index = torch.empty(
                (2, 0), dtype=torch.long, device=result.cross_edge_index.device
            )
            result.cross_edge_type = torch.empty(
                (0,), dtype=torch.long, device=result.cross_edge_type.device
            )
            result.cross_edge_weight = torch.empty(
                (0,), dtype=torch.float, device=result.cross_edge_weight.device
            )
        return result

    return transform


def build_transform(ablation):
    if ablation not in ABLATION_NAMES:
        raise ValueError(f"unknown ablation: {ablation}")
    return _filter_transform(ablation)


class IdentityAlignment(nn.Module):
    def forward(
        self,
        h_s,
        h_t,
        cross_edge_index,
        cross_edge_type,
        cross_edge_weight,
        literal_mask_s,
        literal_mask_t,
    ):
        return h_s, h_t


class ZeroLiteralWitnessPool(nn.Module):
    def forward(
        self,
        h_s,
        h_t,
        cross_edge_index,
        cross_edge_type,
        cross_edge_weight,
        literal_mask_s,
        literal_mask_t,
        batch_s,
        batch_t,
    ):
        batch_size = int(batch_s.max().item()) + 1
        zero = h_s.new_zeros((batch_size, h_s.size(1)))
        return zero, zero


def apply_model_ablation(model, ablation):
    if ablation == "no_structured_alignment":
        model.align = IdentityAlignment()
    elif ablation == "no_literal_pool":
        model.witness = ZeroLiteralWitnessPool()
    return model
