import unittest

from lean_witness_v1.end_to_end_metrics import evaluate, normalize_payload
from lean_witness_v1.statistics_utils import ranking_metrics


class EndToEndMetricsTest(unittest.TestCase):
    def test_raw_candidate_rows_are_normalized(self):
        rows = [
            {
                "problem": "state_a",
                "prem_name": "p1",
                "retrieval_score": 2.0,
                "candidate_rank": 1,
                "candidate_retriever": "bm25",
                "label": 1,
                "num_total_positives": 1,
            }
        ]
        payload = normalize_payload(rows, "raw.json")
        self.assertEqual(payload["candidate_retriever"], "bm25")
        self.assertEqual(payload["rankings"]["state_a"][0]["score"], 2.0)

    def test_missing_positive_is_counted_as_failure(self):
        payload = {
            "rankings": {
                "state_a": [
                    {
                        "score": 0.9,
                        "label": 0,
                        "candidate_rank": 1,
                        "num_total_positives": 2,
                    },
                    {
                        "score": 0.8,
                        "label": 1,
                        "candidate_rank": 2,
                        "num_total_positives": 2,
                    },
                ],
                "state_b": [
                    {
                        "score": 0.7,
                        "label": 0,
                        "candidate_rank": 1,
                        "num_total_positives": 1,
                    }
                ],
            }
        }
        overall, per_problem, _ = evaluate(payload, ranking_ks=[1, 2], candidate_ks=[2])
        self.assertEqual(len(per_problem), 2)
        self.assertAlmostEqual(overall["candidate_recall@2"], 0.25)
        self.assertAlmostEqual(overall["recall@1"], 0.0)
        self.assertAlmostEqual(overall["recall@2"], 0.25)
        self.assertAlmostEqual(overall["mrr"], 0.25)
        self.assertEqual(overall["zero_candidate_positive_groups"], 1)

    def test_checkpoint_metric_keeps_empty_candidate_groups(self):
        metrics = ranking_metrics(
            y_true=[1, 0, 0],
            scores=[0.9, 0.8, 0.7],
            group_ids=[0, 1, 1],
            ks=[1],
            include_empty=True,
        )
        self.assertEqual(metrics["groups"], 2)
        self.assertAlmostEqual(metrics["mrr"], 0.5)


if __name__ == "__main__":
    unittest.main()
