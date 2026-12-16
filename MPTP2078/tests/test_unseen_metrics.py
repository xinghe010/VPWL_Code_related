import json
import tempfile
import unittest
from pathlib import Path

from tools.evaluate_unseen_metrics import (
    clustered_classification_bootstrap,
    evaluate,
    query_ranking_metrics,
)


class UnseenMetricsTest(unittest.TestCase):
    def test_query_ranking_metrics(self):
        result = query_ranking_metrics([0, 1, 1, 0], 2, (1, 2, 4))
        self.assertAlmostEqual(result["reciprocal_rank"], 0.5)
        self.assertAlmostEqual(result["average_precision"], (0.5 + 2 / 3) / 2)
        self.assertEqual(result["by_k"]["1"]["recall"], 0.0)
        self.assertEqual(result["by_k"]["2"]["recall"], 0.5)
        self.assertEqual(result["by_k"]["4"]["recall"], 1.0)

    def test_cluster_bootstrap_is_deterministic(self):
        args = (["c1", "c1", "c2", "c2"], [1, 0, 1, 0], [1, 0, 0, 0])
        left = clustered_classification_bootstrap(*args, replicates=100, seed=7)
        right = clustered_classification_bootstrap(*args, replicates=100, seed=7)
        self.assertEqual(left, right)
        self.assertEqual(left["cluster_count"], 2)

    def test_end_to_end_metrics_with_full_rankings(self):
        with tempfile.TemporaryDirectory() as root_text:
            root = Path(root_text)
            data = root / "data"
            test_rows = [
                ["c1", "p1", 1],
                ["c1", "p2", 0],
                ["c2", "p3", 1],
                ["c2", "p4", 0],
            ]
            for split, rows in (
                ("train", [["tr", "p1", 1], ["tr", "p2", 0]]),
                ("valid", [["va", "p1", 1], ["va", "p2", 0]]),
                ("test", test_rows),
            ):
                path = data / split / "raw" / f"{split}.json"
                path.parent.mkdir(parents=True)
                path.write_text(
                    "".join(json.dumps(row) + "\n" for row in rows),
                    encoding="utf-8",
                )
            predictions = root / "predictions.json"
            predictions.write_text(
                json.dumps(
                    {
                        "y_true": [1, 0, 1, 0],
                        "y_pred": [1, 0, 0, 0],
                        "positive_score": [0.9, 0.1, 0.4, 0.3],
                    }
                ),
                encoding="utf-8",
            )
            rankings = root / "rankings.json"
            rankings.write_text(
                json.dumps({"c1": ["p2", "p1"], "c2": ["p3", "p4"]}),
                encoding="utf-8",
            )
            output = root / "metrics.json"
            result = evaluate(
                data,
                predictions,
                output,
                rankings_path=rankings,
                k_values=(1, 2),
                bootstrap_replicates=50,
                bootstrap_seed=3,
            )
            self.assertAlmostEqual(result["classification"]["acc"], 0.75)
            self.assertAlmostEqual(
                result["full_candidate_ranking"]["mrr_at_depth"], 0.75
            )
            self.assertTrue(output.is_file())


if __name__ == "__main__":
    unittest.main()
