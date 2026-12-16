import sys
import types
import unittest
from collections import defaultdict


sys.modules.setdefault(
    "torch",
    types.SimpleNamespace(
        tensor=lambda value, dtype=None: value,
        long="long",
        float="float",
    ),
)

from lean_witness_v1.graph import Graph
from lean_witness_v1.lean_witness_feature import (
    build_cross_graph_edges,
    build_cross_graph_factors,
)


def explicit_adjacency(result):
    edge_index, edge_type, edge_weight = result
    adjacency = defaultdict(float)
    for src, dst, relation, weight in zip(
        edge_index[0], edge_index[1], edge_type, edge_weight
    ):
        adjacency[(relation, src, dst)] += weight
    return dict(adjacency)


def factorized_adjacency(result):
    node_s, slot_s, node_t, slot_t, factor_rel, factor_weight = result
    adjacency = defaultdict(float)
    for slot, (relation, weight) in enumerate(zip(factor_rel, factor_weight)):
        state_nodes = [node for node, member_slot in zip(node_s, slot_s) if member_slot == slot]
        premise_nodes = [node for node, member_slot in zip(node_t, slot_t) if member_slot == slot]
        for src in state_nodes:
            for dst in premise_nodes:
                adjacency[(relation, src, dst)] += weight
    return dict(adjacency)


class FactorizationTest(unittest.TestCase):
    def test_weighted_relation_adjacency_is_exact(self):
        state = Graph(
            "h : Math.shared x\n\u22a2 Math.shared Math.other x",
            kind="state",
        ).graph
        premise = Graph(
            "Math.shared Math.other x y",
            kind="premise",
        ).graph
        explicit = build_cross_graph_edges(state, premise)
        factors = build_cross_graph_factors(state, premise)
        self.assertEqual(explicit_adjacency(explicit), factorized_adjacency(factors))

    def test_dense_scope_relation_uses_linear_memberships(self):
        state = Graph("\u22a2 " + " ".join(f"s{i}" for i in range(80)), kind="state").graph
        premise = Graph(" ".join(f"p{i}" for i in range(80)), kind="premise").graph
        explicit = build_cross_graph_edges(state, premise)
        factors = build_cross_graph_factors(state, premise)
        edge_count = len(explicit[1])
        membership_count = len(factors[0]) + len(factors[2])
        self.assertGreater(edge_count, membership_count * 10)


if __name__ == "__main__":
    unittest.main()
