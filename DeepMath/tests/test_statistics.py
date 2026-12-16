import unittest

from deepmath_fol_witness.compare_predictions import paired_ranking_bootstrap
from deepmath_fol_witness.holm_correction import holm_adjust
from deepmath_fol_witness.statistics_utils import mcnemar_exact, ranking_metrics


class StatisticsTest(unittest.TestCase):
    def test_grouped_bootstrap_detects_better_ranking(self):
        labels = [1, 0, 0, 1, 0, 0]
        groups = [0, 0, 0, 1, 1, 1]
        ours = [0.9, 0.2, 0.1, 0.8, 0.3, 0.2]
        baseline = [0.1, 0.9, 0.8, 0.2, 0.8, 0.7]
        result = paired_ranking_bootstrap(
            labels, ours, baseline, groups, n_boot=100, seed=7
        )
        self.assertGreater(result["mrr_delta"]["low"], 0)
        self.assertGreater(result["recall@128_delta"]["mean"], -1e-12)

    def test_ranking_metrics_group_by_conjecture(self):
        result = ranking_metrics(
            [1, 0, 0, 1], [0.9, 0.1, 0.2, 0.8], [0, 0, 1, 1], ks=(1,)
        )
        self.assertEqual(result["groups"], 2)
        self.assertEqual(result["mrr"], 1.0)

    def test_mcnemar_exact_counts_disagreement(self):
        result = mcnemar_exact(
            [True, True, False, False], [True, False, True, False]
        )
        self.assertEqual(result["b01"], 1)
        self.assertEqual(result["b10"], 1)

    def test_holm_adjustment_is_monotone_in_sorted_p_values(self):
        adjusted = holm_adjust(
            [
                {"source": "c", "p_value": 0.04},
                {"source": "a", "p_value": 0.01},
                {"source": "b", "p_value": 0.03},
            ],
            alpha=0.05,
        )
        by_rank = sorted(adjusted, key=lambda item: item["holm_rank"])
        values = [item["holm_adjusted_p"] for item in by_rank]
        self.assertEqual(values, sorted(values))
        self.assertAlmostEqual(by_rank[0]["holm_adjusted_p"], 0.03)


if __name__ == "__main__":
    unittest.main()
