import unittest

from eprover_experiment.compare_cascade import compare_results, exact_mcnemar_p


class CompareCascadeTest(unittest.TestCase):
    def test_paired_counts(self):
        ours = {
            "a": {"proved": True},
            "b": {"proved": True},
            "c": {"proved": False},
            "d": {"proved": False},
        }
        baseline = {
            "a": {"proved": True},
            "b": {"proved": False},
            "c": {"proved": True},
            "d": {"proved": False},
        }
        result = compare_results(ours, baseline, bootstrap_samples=100, seed=1)
        self.assertEqual(result["both_solved"], 1)
        self.assertEqual(result["ours_only"], 1)
        self.assertEqual(result["baseline_only"], 1)
        self.assertEqual(result["neither_solved"], 1)
        self.assertEqual(exact_mcnemar_p(1, 1), 1.0)


if __name__ == "__main__":
    unittest.main()
