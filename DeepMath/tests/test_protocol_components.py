import unittest

from deepmath_fol_witness.build_retrieval_candidates import (
    _build_index,
    _rank,
    _tokens,
)
from deepmath_fol_witness.fuse_rankings import fuse_record
from deepmath_fol_witness.formula_parser import fof_formula_transformer
from deepmath_fol_witness.graph import Graph
from deepmath_fol_witness.prepare_deepmath import source_statement_name
from deepmath_fol_witness.protocol_audit import _stable_json_sha256


class ProtocolComponentTest(unittest.TestCase):
    def test_protocol_hash_is_independent_of_json_key_order(self):
        self.assertEqual(
            _stable_json_sha256({"b": 2, "a": 1}),
            _stable_json_sha256({"a": 1, "b": 2}),
        )

    def test_bm25_tokens_ignore_statement_name_and_role(self):
        tokens = _tokens("fof(secret_name,conjecture,(p(a)&q(b))).")
        self.assertNotIn("secret_name", tokens)
        self.assertNotIn("conjecture", tokens)
        self.assertEqual(tokens, ["p", "a", "q", "b"])

    def test_chronological_rank_never_returns_future_formula(self):
        statements = {
            "old_a": "fof(old_a,axiom,p(a)).",
            "old_b": "fof(old_b,axiom,q(b)).",
            "future": "fof(future,axiom,target_token(c)).",
        }
        bank = ["old_a", "old_b", "future"]
        postings, lengths, prefix_lengths = _build_index(statements, bank)
        ranked = _rank(
            "fof(query,conjecture,target_token(c)).",
            bank,
            postings,
            lengths,
            2,
            excluded="query",
            max_document_id=2,
            prefix_lengths=prefix_lengths,
        )
        self.assertEqual({name for name, _ in ranked}, {"old_a", "old_b"})
        self.assertNotIn("future", {name for name, _ in ranked})

    def test_mizar_identifier_preserves_double_underscore(self):
        statement = "fof(rqLessOrEqual__r1_xxreal_0,axiom,p(a))."
        self.assertEqual(
            source_statement_name(statement, "fallback"),
            "rqLessOrEqual__r1_xxreal_0",
        )

    def test_nested_quantifier_shadowing_uses_nearest_binder(self):
        formula = "fof(t,axiom,(! [X] : (? [X] : p(X))))."
        graph = Graph(fof_formula_transformer(formula), rename=False).graph
        outer = next(node for node in graph if node.name == "!")
        inner = next(node for node in graph if node.name == "?")
        literal = next(node for node in graph if node.name == "p")
        outer_variable = outer.quantified_variable[0]
        inner_variable = inner.quantified_variable[0]

        self.assertIs(literal.children[0], inner_variable)
        self.assertIsNot(literal.children[0], outer_variable)

    def test_direct_fol_contextual_polarity_preserves_connectives(self):
        implication = (
            "fof(t,axiom,(! [X] : (human(X) => mortal(X))))."
        )
        graph = Graph(fof_formula_transformer(implication), rename=False).graph
        human = next(node for node in graph if node.name == "human")
        mortal = next(node for node in graph if node.name == "mortal")
        self.assertEqual(human.polarity, -1)
        self.assertEqual(mortal.polarity, 1)

        biconditional = "fof(t,axiom,(p(a) <=> q(a)))."
        graph = Graph(fof_formula_transformer(biconditional), rename=False).graph
        self.assertEqual(
            {node.polarity for node in graph if node.name in {"p", "q"}},
            {0},
        )

    def test_fusion_preserves_candidate_pool_and_labels(self):
        record = {
            "problem": "p1",
            "items": [
                {
                    "premise": "a",
                    "retrieval_score": 3.0,
                    "score": 0.1,
                    "label": 1,
                },
                {
                    "premise": "b",
                    "retrieval_score": 1.0,
                    "score": 0.9,
                    "label": 0,
                },
            ],
        }
        fused = fuse_record(record, 0.5)
        original = {
            item["premise"]: item["label"] for item in record["items"]
        }
        result = {
            item["premise"]: item["label"] for item in fused["items"]
        }
        self.assertEqual(result, original)
        self.assertEqual(fused["fusion"]["alpha_lpwl"], 0.5)


if __name__ == "__main__":
    unittest.main()
