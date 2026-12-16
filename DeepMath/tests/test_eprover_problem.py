import tempfile
import unittest
from pathlib import Path

from deepmath_fol_witness.evaluate_eprover_deepmath import write_topk_problem


class EProverProblemTest(unittest.TestCase):
    def test_target_role_is_forced_to_conjecture(self):
        statements = {
            "p1": "fof(p1,axiom,p(a)).",
            "goal": "fof(goal,axiom,q(a)).",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "problem.p"
            write_topk_problem(str(path), statements, "goal", ["p1"])
            text = path.read_text(encoding="utf-8")
        self.assertIn("fof(p1,axiom,p(a)).", text)
        self.assertIn("fof(goal,conjecture,q(a)).", text)


if __name__ == "__main__":
    unittest.main()
