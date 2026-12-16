from copy import deepcopy
import json
import unittest
from r45_data import Graph, fof_formula_transformer
from r45_compiler import compile_pair, verify_record
from r45_unify import unify, replay
from resolution import resolvent


def graph(text):
    return Graph(fof_formula_transformer(f"fof(example, axiom, {text}).")).graph


class CertificationTests(unittest.TestCase):
    def setUp(self):
        self.q = graph("(! [X] : ( ~ (p(f(X),X)) | r(X)))")
        self.p = graph("(p(f(a),a) | s(a))")
        records = compile_pair(self.q, self.p, True)["records"]
        pivot = next(r for r in records if r["relation"] == "complementary_literal")
        self.pivot = json.loads(json.dumps(pivot))

    def test_resolvent(self):
        a = ("f", "term:a", ())
        self.assertEqual(resolvent(self.q, self.p, self.pivot),
                         [(1, ("f", "atom:r", (a,))), (1, ("f", "atom:s", (a,)))])

    def test_bad_path(self):
        bad = deepcopy(self.pivot)
        bad["metadata"]["source_path"] = [0]
        self.assertFalse(verify_record(self.q, self.p, bad))

    def test_not_a_clause(self):
        implication = graph("(! [X] : (p(f(X),X) => r(X)))")
        records = compile_pair(implication, self.p, True)["records"]
        pivot = next(r for r in records if r["relation"] == "complementary_literal")
        with self.assertRaises(ValueError):
            resolvent(implication, self.p, pivot)

    def test_indirect_cycle(self):
        alternative = graph("(! [Y] : (p(Y,f(Y)) | s(Y)))")
        relations = compile_pair(self.q, alternative, True)["records"]
        self.assertFalse(any(r["relation"] == "complementary_literal" for r in relations))

    def test_normalized_images_and_tampering(self):
        x, y, a = ("v", "Q:x"), ("v", "C:y"), ("f", "term:a", ())
        left = ("f", "atom:p", (x, x))
        right = ("f", "atom:p", (y, a))
        proof = unify(left, right)
        self.assertEqual(dict(proof["substitution"]), {"Q:x": a, "C:y": a})
        self.assertTrue(replay(left, right, proof))
        proof["trace"].append(("delete",))
        self.assertFalse(replay(left, right, proof))

    def test_repeated_equality_targets(self):
        eq, target = graph("a=b"), graph("p(a,a)")
        records = compile_pair(eq, target, True)["records"]
        sides = [r for r in records if r["relation"] == "equality_lhs"]
        self.assertEqual({r["metadata"]["target_path"] for r in sides}, {(0,), (1,)})
        sides[0]["metadata"]["target_path"] = sides[1]["metadata"]["target_path"]
        self.assertFalse(verify_record(eq, target, sides[0]))


if __name__ == "__main__":
    unittest.main()
