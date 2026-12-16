import argparse
import json
import time

import torch

from lean_witness_v1.graph import Graph
from lean_witness_v1.lean_witness_feature import (
    REL_NAMES,
    build_cross_graph_edges,
    build_cross_graph_factors,
)


def timed(fn, repeats):
    durations = []
    result = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = fn()
        durations.append(time.perf_counter() - started)
    return result, sum(durations) / len(durations)


def verify_weighted_adjacency(explicit, factors, num_state_nodes, num_premise_nodes):
    edge_index, edge_type, edge_weight = explicit
    dense_explicit = torch.zeros(len(REL_NAMES), num_state_nodes, num_premise_nodes)
    dense_explicit.index_put_(
        (edge_type, edge_index[0], edge_index[1]),
        edge_weight,
        accumulate=True,
    )

    node_s, slot_s, node_t, slot_t, factor_rel, factor_weight = factors
    dense_factorized = torch.zeros_like(dense_explicit)
    for slot in range(factor_rel.numel()):
        state_nodes = node_s[slot_s == slot]
        premise_nodes = node_t[slot_t == slot]
        rows = state_nodes.repeat_interleave(premise_nodes.numel())
        cols = premise_nodes.repeat(state_nodes.numel())
        values = factor_weight[slot].expand(rows.numel())
        rels = factor_rel[slot].expand(rows.numel())
        dense_factorized.index_put_((rels, rows, cols), values, accumulate=True)

    torch.testing.assert_close(dense_factorized, dense_explicit)


def main():
    parser = argparse.ArgumentParser(description="Compare explicit witness edges with symbolic factor slots.")
    parser.add_argument("--state_nodes", type=int, default=200)
    parser.add_argument("--premise_nodes", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--skip_check", action="store_true")
    args = parser.parse_args()

    shared = max(1, min(args.state_nodes, args.premise_nodes) // 4)
    state_tokens = [f"Math.shared{i % shared}" for i in range(args.state_nodes)]
    premise_tokens = [f"Math.shared{i % shared}" for i in range(args.premise_nodes)]
    state_graph = Graph("\u22a2 " + " ".join(state_tokens), kind="state").graph
    premise_graph = Graph(" ".join(premise_tokens), kind="premise").graph

    explicit, explicit_seconds = timed(
        lambda: build_cross_graph_edges(state_graph, premise_graph), args.repeats
    )
    factors, factor_seconds = timed(
        lambda: build_cross_graph_factors(state_graph, premise_graph), args.repeats
    )

    if not args.skip_check:
        verify_weighted_adjacency(
            explicit, factors, len(state_graph), len(premise_graph)
        )

    memberships = factors[0].numel() + factors[2].numel()
    payload = {
        "state_nodes": len(state_graph),
        "premise_nodes": len(premise_graph),
        "explicit_edges": explicit[1].numel(),
        "factor_slots": factors[4].numel(),
        "factor_memberships": memberships,
        "explicit_build_seconds": explicit_seconds,
        "factor_build_seconds": factor_seconds,
        "build_speedup": explicit_seconds / max(factor_seconds, 1e-12),
        "representation_reduction": explicit[1].numel() / max(memberships, 1),
        "weighted_adjacency_check": not args.skip_check,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
