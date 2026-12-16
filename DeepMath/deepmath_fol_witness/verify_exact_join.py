"""Numerically verify exact Join-Tensor similarity propagation.

The reference path materialises every similarity biclique edge.  The tested
path keeps only node-to-slot memberships.  Both paths call the same linear
relation transform and use the same weighted mean normalization, so matching
forward values and gradients is the executable contract behind the paper's
exactness claim.
"""

import argparse
import json

import torch

from .model import HybridProofWitnessLayer
from .unification_feature import REL_NAMES, SIM_RELATIONS


def _materialize_edges(
    source_node,
    source_slot,
    target_node,
    target_slot,
    join_rel,
    join_weight,
):
    sources = []
    targets = []
    relations = []
    weights = []
    for slot in range(join_rel.numel()):
        slot_sources = source_node[source_slot == slot]
        slot_targets = target_node[target_slot == slot]
        for target in slot_targets.tolist():
            for source in slot_sources.tolist():
                sources.append(source)
                targets.append(target)
                relations.append(int(join_rel[slot]))
                weights.append(float(join_weight[slot]))
    device = source_node.device
    return (
        torch.tensor([sources, targets], dtype=torch.long, device=device),
        torch.tensor(relations, dtype=torch.long, device=device),
        torch.tensor(weights, dtype=join_weight.dtype, device=device),
    )


def _random_memberships(num_src, num_dst, num_slots, *, device, dtype):
    source_slot = torch.randint(0, num_slots, (num_src,), device=device)
    target_slot = torch.randint(0, num_slots, (num_dst,), device=device)

    # Ensure every relation slot has support on both sides.
    source_slot[:num_slots] = torch.arange(num_slots, device=device)
    target_slot[:num_slots] = torch.arange(num_slots, device=device)
    source_node = torch.arange(num_src, device=device)
    target_node = torch.arange(num_dst, device=device)
    relation_choices = torch.tensor(
        SIM_RELATIONS, dtype=torch.long, device=device
    )
    join_rel = relation_choices[
        torch.randint(0, len(SIM_RELATIONS), (num_slots,), device=device)
    ]
    join_weight = torch.rand(num_slots, device=device, dtype=dtype) + 0.1
    return (
        source_node,
        source_slot,
        target_node,
        target_slot,
        join_rel,
        join_weight,
    )


def verify(trials=20, dim=16, tolerance=1e-5, device="cpu"):
    torch.manual_seed(1729)
    device = torch.device(device)
    dtype = torch.float64
    forward_errors = []
    degree_errors = []
    input_gradient_errors = []
    weight_gradient_errors = []

    for _ in range(trials):
        join_layer = HybridProofWitnessLayer(
            dim,
            len(REL_NAMES),
            rel_dim=8,
            dropout=0.0,
            use_attention=True,
        ).to(device=device, dtype=dtype)
        explicit_layer = HybridProofWitnessLayer(
            dim,
            len(REL_NAMES),
            rel_dim=8,
            dropout=0.0,
            use_attention=True,
        ).to(device=device, dtype=dtype)
        explicit_layer.load_state_dict(join_layer.state_dict())

        num_src = 13
        num_dst = 11
        num_slots = 4
        memberships = _random_memberships(
            num_src, num_dst, num_slots, device=device, dtype=dtype
        )
        (
            source_node,
            source_slot,
            target_node,
            target_slot,
            join_rel,
            join_weight,
        ) = memberships
        edge_index, edge_type, edge_weight = _materialize_edges(*memberships)

        h_join = torch.randn(
            num_src, dim, device=device, dtype=dtype, requires_grad=True
        )
        h_explicit = h_join.detach().clone().requires_grad_(True)
        h_dst = torch.randn(num_dst, dim, device=device, dtype=dtype)

        join_channels, join_degrees = join_layer._join_similarity_channels(
            h_join,
            h_dst,
            source_node,
            source_slot,
            target_node,
            target_slot,
            join_rel,
            join_weight,
        )
        explicit_channels, explicit_degrees = (
            explicit_layer._explicit_similarity_channels(
                h_explicit,
                h_dst,
                edge_index,
                edge_type,
                edge_weight,
            )
        )
        forward_errors.append(
            float((join_channels - explicit_channels).abs().max().item())
        )
        degree_errors.append(
            float((join_degrees - explicit_degrees).abs().max().item())
        )

        probe = torch.randn_like(join_channels)
        (join_channels * probe).sum().backward()
        (explicit_channels * probe).sum().backward()
        input_gradient_errors.append(
            float((h_join.grad - h_explicit.grad).abs().max().item())
        )
        weight_gradient_errors.append(
            float(
                (
                    join_layer.sim_weight.grad
                    - explicit_layer.sim_weight.grad
                )
                .abs()
                .max()
                .item()
            )
        )

    result = {
        "trials": trials,
        "dtype": "float64",
        "device": str(device),
        "tolerance": tolerance,
        "forward_max_error": max(forward_errors, default=0.0),
        "degree_max_error": max(degree_errors, default=0.0),
        "input_gradient_max_error": max(input_gradient_errors, default=0.0),
        "weight_gradient_max_error": max(weight_gradient_errors, default=0.0),
        "reference": "materialized similarity bicliques",
        "tested": "node-to-slot exact Join-Tensor",
    }
    result["passed"] = all(
        result[key] < tolerance
        for key in (
            "forward_max_error",
            "degree_max_error",
            "input_gradient_max_error",
            "weight_gradient_max_error",
        )
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--dim", type=int, default=16)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output_json", default="")
    args = parser.parse_args()
    result = verify(
        trials=args.trials,
        dim=args.dim,
        tolerance=args.tolerance,
        device=args.device,
    )
    print(json.dumps(result, indent=2), flush=True)
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
