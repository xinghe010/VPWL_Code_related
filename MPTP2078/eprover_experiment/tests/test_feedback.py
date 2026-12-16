import json
import tempfile
import unittest
from pathlib import Path

from eprover_experiment.build_feedback import build_feedback_corpus


class FeedbackTest(unittest.TestCase):
    def test_proof_positive_overrides_hard_negative_candidates(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train = root / "base_train.json"
            train.write_text(json.dumps([["goal", "known", 1]]), encoding="utf-8")
            for round_index, used in ((1, ["p1"]), (2, ["p2"])):
                round_dir = root / f"round_{round_index:02d}"
                fixed = round_dir / "fixed_k"
                fixed.mkdir(parents=True)
                (round_dir / "rankings_1024.json").write_text(
                    json.dumps({"problem": ["p1", "p2", "known", "n1", "n2"]}),
                    encoding="utf-8",
                )
                k_results = {
                    str(k): {"proved": k == 64, "used_axioms": used if k == 64 else []}
                    for k in (64, 128, 256, 512, 1024)
                }
                (fixed / "evaluation_results.json").write_text(
                    json.dumps(
                        {
                            "problem": {
                                "conjecture_name": "goal",
                                "k_results": k_results,
                            }
                        }
                    ),
                    encoding="utf-8",
                )
            output = root / "feedback.json"
            payload = build_feedback_corpus(
                work_dir=root,
                through_round=2,
                base_train_json=train,
                output_json=output,
                k_values=[64, 128, 256, 512, 1024],
                hard_negative_ratio=1.0,
                hard_negative_topn=5,
            )
        positives = {tuple(item[:2]) for item in payload["triples"] if item[2] == 1}
        negatives = {tuple(item[:2]) for item in payload["triples"] if item[2] == 0}
        self.assertEqual(positives, {("goal", "p1"), ("goal", "p2")})
        self.assertNotIn(("goal", "known"), negatives)
        self.assertTrue(positives.isdisjoint(negatives))


if __name__ == "__main__":
    unittest.main()

