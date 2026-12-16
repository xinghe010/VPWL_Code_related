import importlib
import random
import sys
import types
import unittest
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PACKAGE = "deepmath_fol_witness"

had_torch = "torch" in sys.modules
if not had_torch:
    sys.modules["torch"] = types.SimpleNamespace(
        tensor=lambda value, dtype=None: value,
        long="long",
        float="float",
    )

graph_module = importlib.import_module(f"{PACKAGE}.graph")
feature = importlib.import_module(f"{PACKAGE}.unification_feature")
NODE_KIND_FUNCTOR = graph_module.NODE_KIND_FUNCTOR
NODE_KIND_EQUAL = graph_module.NODE_KIND_EQUAL
NODE_KIND_VARIABLE = graph_module.NODE_KIND_VARIABLE
if not had_torch:
    sys.modules.pop("torch", None)


class Node:
    def __init__(
        self,
        node_id,
        name,
        kind,
        *,
        children=None,
        literal=False,
        polarity=1,
        scope_depth=0,
    ):
        self.id = node_id
        self.name = name
        self.kind = kind
        self.children = list(children or [])
        self.is_literal_root = literal
        self.polarity = polarity
        self.scope_depth = scope_depth


def adjacency(edge_result):
    edge_index, edge_type, edge_weight = edge_result
    output = defaultdict(float)
    for source, target, relation, weight in zip(
        edge_index[0], edge_index[1], edge_type, edge_weight
    ):
        output[(relation, source, target)] += weight
    return dict(output)


def join_adjacency(witness):
    output = defaultdict(float)
    for source, target, relation, weight in zip(
        witness["residual_edge_index"][0],
        witness["residual_edge_index"][1],
        witness["residual_edge_type"],
        witness["residual_edge_weight"],
    ):
        output[(relation, source, target)] += weight
    for slot, (relation, weight) in enumerate(
        zip(witness["join_rel"], witness["join_weight"])
    ):
        state_nodes = [
            node
            for node, member in zip(
                witness["join_node_s"], witness["join_slot_s"]
            )
            if member == slot
        ]
        premise_nodes = [
            node
            for node, member in zip(
                witness["join_node_t"], witness["join_slot_t"]
            )
            if member == slot
        ]
        for source in state_nodes:
            for target in premise_nodes:
                output[(relation, source, target)] += weight
    return dict(output)


def random_graph(seed, size=12):
    rng = random.Random(seed)
    graph = []
    for node_id in range(size):
        choice = rng.choice(["variable", "constant", "functor"])
        if choice == "variable":
            node = Node(
                node_id,
                rng.choice(["X", "Y", "VAR"]),
                NODE_KIND_VARIABLE,
            )
        elif choice == "constant" or node_id == 0:
            node = Node(node_id, rng.choice(["a", "b", "c"]), -1)
        else:
            arity = rng.randint(1, min(2, node_id))
            node = Node(
                node_id,
                rng.choice(["p", "q", "f", "g"]),
                NODE_KIND_FUNCTOR,
                children=rng.sample(graph, arity),
                literal=rng.choice([False, True]),
                polarity=rng.choice([-1, 0, 1]),
            )
        node.scope_depth = rng.randint(0, 3)
        graph.append(node)
    return graph


class ExactJoinRelationTest(unittest.TestCase):
    def test_random_join_encoding_matches_indexed_explicit_adjacency(self):
        for seed in range(100):
            conjecture = random_graph(seed)
            premise = random_graph(seed + 1000)
            expected = adjacency(
                feature.build_indexed_cross_graph_edges(
                    conjecture, premise, standardize_apart=True
                )
            )
            actual = join_adjacency(
                feature.build_exact_join_witness(
                    conjecture, premise, standardize_apart=True
                )
            )
            self.assertEqual(expected, actual, msg=f"seed={seed}")

    def test_indexed_unification_has_no_false_negative_against_brute_force(self):
        for seed in range(50):
            conjecture = random_graph(seed + 2000, size=9)
            premise = random_graph(seed + 3000, size=10)
            conj_terms, prem_terms = feature._standardized_terms(
                conjecture, premise, True
            )
            brute = {
                (left.id, right.id)
                for left in conjecture
                for right in premise
                if left.id in conj_terms and right.id in prem_terms
                if feature._unify(
                    conj_terms[left.id], prem_terms[right.id]
                )
                is not None
            }
            indexed = set(
                feature._indexed_unifiable_pairs(
                    conjecture, premise, conj_terms, prem_terms
                )
            )
            self.assertEqual(brute, indexed, msg=f"seed={seed}")

    def test_standardization_apart_fixes_cross_formula_occurs_check(self):
        left_var = Node(0, "X", NODE_KIND_VARIABLE)
        right_var = Node(0, "X", NODE_KIND_VARIABLE)
        right_func = Node(
            1, "f", NODE_KIND_FUNCTOR, children=[right_var]
        )
        legacy_left = feature.node_to_term(left_var)
        legacy_right = feature.node_to_term(right_func)
        self.assertIsNone(feature._unify(legacy_left, legacy_right))

        separated_left = feature.node_to_term(left_var, "q:")
        separated_right = feature.node_to_term(right_func, "p:")
        self.assertIsNotNone(
            feature._unify(separated_left, separated_right)
        )

    def test_join_slots_contain_only_similarity_relations(self):
        for seed in range(30):
            witness = feature.build_exact_join_witness(
                random_graph(seed + 4000),
                random_graph(seed + 5000),
                standardize_apart=True,
            )
            self.assertTrue(
                all(
                    int(relation) in feature.SIM_RELATION_SET
                    for relation in witness["join_rel"]
                )
            )
            self.assertTrue(
                all(
                    int(relation) in feature.STRICT_RELATION_SET
                    for relation in witness["residual_edge_type"]
                )
            )

    def test_equality_rewrite_candidate_is_detected(self):
        left_a = Node(2, "a", -1)
        left_f = Node(1, "f", NODE_KIND_FUNCTOR, children=[left_a])
        left_b = Node(3, "b", -1)
        equality = Node(
            0,
            "=",
            NODE_KIND_EQUAL,
            children=[left_f, left_b],
            literal=True,
            polarity=1,
        )
        right_a = Node(2, "a", -1)
        right_f = Node(1, "f", NODE_KIND_FUNCTOR, children=[right_a])
        predicate = Node(
            0,
            "p",
            NODE_KIND_FUNCTOR,
            children=[right_f],
            literal=True,
            polarity=1,
        )
        witness = feature.build_exact_join_witness(
            [equality, left_f, left_a, left_b],
            [predicate, right_f, right_a],
            standardize_apart=True,
        )
        self.assertIn(
            feature.REL_EQUALITY_REWRITE,
            witness["residual_edge_type"],
        )


if __name__ == "__main__":
    unittest.main()
