import unittest

from lean_witness_v1.tune_score_fusion import fuse_payload, tune


def item(name, model_score, retrieval_score, rank, label):
    return {
        "premise": name,
        "score": model_score,
        "model_score": model_score,
        "retrieval_score": retrieval_score,
        "candidate_rank": rank,
        "label": label,
        "num_total_positives": 1,
    }


class ScoreFusionTest(unittest.TestCase):
    def test_weight_one_recovers_retrieval_order(self):
        payload = {
            "rankings": {
                "q": [
                    item("wrong", 0.9, 0.1, 2, 0),
                    item("right", 0.1, 0.9, 1, 1),
                ]
            }
        }
        fused = fuse_payload(payload, 1.0)
        self.assertEqual(fused["rankings"]["q"][0]["premise"], "right")

    def test_validation_selects_better_weight(self):
        payload = {
            "rankings": {
                "q": [
                    item("wrong", 0.9, 0.1, 2, 0),
                    item("right", 0.1, 0.9, 1, 1),
                ]
            }
        }
        selected, _, metrics, _ = tune(
            payload,
            [0.0, 1.0],
            ranking_ks=[1, 10],
            candidate_ks=[2],
        )
        self.assertEqual(selected, 1.0)
        self.assertEqual(metrics["recall@1"], 1.0)


if __name__ == "__main__":
    unittest.main()
