import json
import tempfile
import unittest
from pathlib import Path

from eprover_experiment.cascade_feedback import build_cascade_feedback


class CascadeFeedbackTest(unittest.TestCase):
    def test_bootstrap_and_cascade_are_merged_with_positive_precedence(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = root / "base.json"
            base.write_text(json.dumps([["goal", "known", 1]]), encoding="utf-8")
            bootstrap = root / "bootstrap.json"
            bootstrap.write_text(
                json.dumps(
                    [
                        ["goal", "p1", 1, 1, 2.0],
                        ["goal", "p2", 0, 0, 1.0],
                    ]
                ),
                encoding="utf-8",
            )
            round_dir = root / "round_01"
            cascade = round_dir / "cascade"
            cascade.mkdir(parents=True)
            (round_dir / "rankings_1024.json").write_text(
                json.dumps({"problem": ["p2", "p1", "known", "n1"]}),
                encoding="utf-8",
            )
            (cascade / "cascade_results.json").write_text(
                json.dumps(
                    {
                        "problem": {
                            "conjecture_name": "goal",
                            "proved": True,
                            "proved_k": 32,
                            "used_axioms": ["p2"],
                        }
                    }
                ),
                encoding="utf-8",
            )
            output = root / "feedback.json"
            payload = build_cascade_feedback(
                work_dir=root,
                round_indices=[1],
                base_train_json=base,
                output_json=output,
                bootstrap_feedback_json=bootstrap,
                hard_negative_topn=4,
            )
        positives = {(row[0], row[1]) for row in payload["triples"] if row[2] == 1}
        negatives = {(row[0], row[1]) for row in payload["triples"] if row[2] == 0}
        self.assertEqual(positives, {("goal", "p1"), ("goal", "p2")})
        self.assertTrue(positives.isdisjoint(negatives))
        self.assertNotIn(("goal", "known"), negatives)
        self.assertTrue(all(len(row) == 5 for row in payload["triples"]))


if __name__ == "__main__":
    unittest.main()
