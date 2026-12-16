import math
import unittest

from lpwl_v72.metrics import binary_metrics, mean_sd_t95


class MetricsTest(unittest.TestCase):
    def test_binary_metrics_and_rank_metrics(self):
        result = binary_metrics(
            [0, 0, 1, 1],
            [0, 0, 0, 1],
            [0.1, 0.4, 0.35, 0.8],
        )
        self.assertAlmostEqual(result["acc"], 0.75)
        self.assertAlmostEqual(result["precision"], 1.0)
        self.assertAlmostEqual(result["recall"], 0.5)
        self.assertAlmostEqual(result["f1"], 2.0 / 3.0)
        self.assertAlmostEqual(result["mcc"], 1.0 / math.sqrt(3.0))
        self.assertAlmostEqual(result["auroc"], 0.75)
        self.assertAlmostEqual(result["auprc"], 5.0 / 6.0)

    def test_five_seed_t_interval(self):
        result = mean_sd_t95([1, 2, 3, 4, 5])
        self.assertEqual(result["n"], 5)
        self.assertEqual(result["df"], 4)
        self.assertAlmostEqual(result["mean"], 3.0)
        self.assertAlmostEqual(result["sample_sd"], math.sqrt(2.5))
        self.assertAlmostEqual(result["ci95_low"], 1.0367568, places=6)
        self.assertAlmostEqual(result["ci95_high"], 4.9632432, places=6)


if __name__ == "__main__":
    unittest.main()
