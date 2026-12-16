import unittest

from eprover_experiment.evaluate import build_fixed_k_summary, extract_used_axioms


class EvaluateTest(unittest.TestCase):
    def test_extracts_only_proof_file_references(self):
        output = """
        # SZS status Theorem
        # SZS output start CNFRefutation
        fof(a1, axiom, p(a), file('/tmp/x.p', a1)).
        fof(goal, conjecture, p(a), file('/tmp/x.p', goal)).
        # SZS output end CNFRefutation
        """
        self.assertEqual(extract_used_axioms(output, "goal"), ["a1"])

    def test_fixed_k_counts_are_independent(self):
        results = {
            "a": {
                "k_results": {
                    "64": {"proved": True, "szs_status": "Theorem", "proof_time_seconds": 1.0},
                    "128": {"proved": False, "szs_status": "GaveUp", "proof_time_seconds": 2.0},
                }
            },
            "b": {
                "k_results": {
                    "64": {"proved": False, "szs_status": "GaveUp", "proof_time_seconds": 2.0},
                    "128": {"proved": True, "szs_status": "Theorem", "proof_time_seconds": 1.0},
                }
            },
        }
        summary = build_fixed_k_summary(results, [64, 128], 2)
        self.assertEqual(summary["by_k"]["64"]["solved_problems"], ["a"])
        self.assertEqual(summary["by_k"]["128"]["solved_problems"], ["b"])
        self.assertEqual(summary["union_across_k_count"], 2)


if __name__ == "__main__":
    unittest.main()

