import importlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PACKAGE = "deepmath_fol_witness"

try:
    import lark  # noqa: F401
except ImportError:
    lark = None

if lark is not None:
    had_torch = "torch" in sys.modules
    if not had_torch:
        sys.modules["torch"] = types.SimpleNamespace(
            tensor=lambda value, dtype=None: value,
            long="long",
            float="float",
        )
    clausify = importlib.import_module(f"{PACKAGE}.clausify_deepmath")
    parser_module = importlib.import_module(f"{PACKAGE}.formula_parser")
    graph_module = importlib.import_module(f"{PACKAGE}.graph")
    feature = importlib.import_module(f"{PACKAGE}.unification_feature")
    if not had_torch:
        sys.modules.pop("torch", None)
else:
    clausify = parser_module = graph_module = feature = None


@unittest.skipIf(lark is None, "lark parser runtime is unavailable")
class ClauseLiftingTest(unittest.TestCase):
    def test_parser_accepts_conjecture_role(self):
        parsed = parser_module.fof_formula_transformer(
            "fof(goal,conjecture,p(a))."
        )
        self.assertTrue(parsed)

    def test_conjecture_role_requests_negated_clausification(self):
        statement = "fof(goal,axiom,(p(a)=>q(a)))."
        self.assertEqual(
            clausify._replace_role(statement, "conjecture"),
            "fof(goal,conjecture,(p(a)=>q(a))).",
        )

    def test_eprover_cnf_is_converted_to_parser_compatible_fof(self):
        clauses = [
            "cnf(c_1,plain,(~p(X)|~q(X)|r(X,esk1_0(X)))).",
            "cnf(c_2,plain,(~p(X)|~q(X)|s(esk1_0(X)))).",
        ]
        lifted = clausify.cnf_statements_to_fof("example", clauses)
        tree = parser_module.fof_formula_transformer(lifted)
        graph = graph_module.Graph(tree, rename=False).graph
        self.assertTrue(graph)
        self.assertEqual(lifted.count("! [X]"), 2)

    def test_clause_lifted_complementary_pivot_is_detected(self):
        left = clausify.cnf_statements_to_fof(
            "left", ["cnf(c_1,plain,(r(X,f(X))))."]
        )
        right = clausify.cnf_statements_to_fof(
            "right", ["cnf(c_2,plain,(~r(a,Z)))."]
        )
        left_graph = graph_module.Graph(
            parser_module.fof_formula_transformer(left), rename=False
        ).graph
        right_graph = graph_module.Graph(
            parser_module.fof_formula_transformer(right), rename=False
        ).graph
        witness = feature.build_exact_join_witness(
            left_graph, right_graph, standardize_apart=True
        )
        self.assertIn(feature.REL_COMPLEMENT, witness["residual_edge_type"])

    def test_inequality_is_normalized_as_negative_equality(self):
        lifted = clausify.cnf_statements_to_fof(
            "neq", ["cnf(c_1,plain,(f(X)!=a))."]
        )
        self.assertIn("~(f(X)=a)", lifted)
        parser_module.fof_formula_transformer(lifted)

    def test_resume_contract_binds_jobs_inputs_and_source(self):
        jobs = [("p1", "fof(p1,axiom,p(a)).", "positive")]
        inputs = {
            "statements": "s",
            "problem_metadata": "m",
            "node_dict": "n",
            "eprover": "e",
        }
        with tempfile.TemporaryDirectory() as directory:
            source_path = Path(directory) / "clausifier.py"
            source_path.write_text("version = 1\n", encoding="utf-8")
            payload, contract = clausify._build_resume_contract(
                jobs,
                inputs,
                False,
                0,
                source_path=str(source_path),
            )
            self.assertEqual(payload["job_count"], 1)

            changed_jobs = [("p1", "fof(p1,axiom,q(a)).", "positive")]
            _, jobs_contract = clausify._build_resume_contract(
                changed_jobs,
                inputs,
                False,
                0,
                source_path=str(source_path),
            )
            self.assertNotEqual(contract, jobs_contract)

            changed_inputs = dict(inputs, eprover="different")
            _, inputs_contract = clausify._build_resume_contract(
                jobs,
                changed_inputs,
                False,
                0,
                source_path=str(source_path),
            )
            self.assertNotEqual(contract, inputs_contract)

            source_path.write_text("version = 2\n", encoding="utf-8")
            _, source_contract = clausify._build_resume_contract(
                jobs,
                inputs,
                False,
                0,
                source_path=str(source_path),
            )
            self.assertNotEqual(contract, source_contract)

    def test_resume_cache_accepts_only_matching_unique_records(self):
        jobs = [("p1", "fof(p1,axiom,p(a)).", "positive")]
        contract = "contract-sha256"
        record = {
            "index": 0,
            "name": "p1",
            "variant": "positive",
            "lifted": "fof(p1,axiom,p(a)).",
            "clause_count": 1,
            "node_names": ["p", "a"],
            "resume_contract_sha256": contract,
        }
        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "resume.jsonl"
            cache_path.write_text(
                json.dumps(record) + "\n",
                encoding="utf-8",
            )
            cached = clausify._load_resume_cache(
                str(cache_path), jobs, contract
            )
            self.assertEqual(cached[0]["name"], "p1")

            with self.assertRaisesRegex(ValueError, "contract does not match"):
                clausify._load_resume_cache(
                    str(cache_path), jobs, "stale-contract"
                )

            cache_path.write_text(
                json.dumps(record) + "\n" + json.dumps(record) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "repeats job index"):
                clausify._load_resume_cache(
                    str(cache_path), jobs, contract
                )


if __name__ == "__main__":
    unittest.main()
