import tempfile
import unittest
from pathlib import Path

from eprover_experiment.mptp import parse_problem, split_tptp_statements


class MPTPParserTest(unittest.TestCase):
    def test_multiline_fof_and_comment(self):
        source = """
        % ignored
        fof(a1, axiom,
          (p(a) => q(a))).
        fof(goal, conjecture, q(a)).
        """
        statements = split_tptp_statements(source)
        self.assertEqual(len(statements), 2)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "demo.p"
            path.write_text(source, encoding="utf-8")
            problem = parse_problem("demo", temp)
        self.assertEqual(problem.conjecture_name, "goal")
        self.assertEqual(list(problem.axioms), ["a1"])

    def test_comment_marker_inside_quoted_atom_is_preserved(self):
        source = "fof(a1,axiom,p('x%y')).\nfof(g,conjecture,p('x%y')).\n"
        statements = split_tptp_statements(source)
        self.assertIn("x%y", statements[0])


if __name__ == "__main__":
    unittest.main()

