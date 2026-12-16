import json
import tempfile
import unittest
from pathlib import Path

from eprover_experiment.cascade_evaluate import build_cascade_summary
from eprover_experiment.cascade_summarize import summarize_cascade_rounds


class CascadeProtocolTest(unittest.TestCase):
    def test_first_success_stages_are_disjoint_and_prefix_is_cumulative(self):
        results = {
            "a": {"proved": True, "proved_k": 32, "proof_time_seconds": 1.0, "selected_count": 32, "used_axioms": ["p"], "attempts": {"32": {"szs_status": "Theorem"}}},
            "b": {"proved": True, "proved_k": 128, "proof_time_seconds": 2.0, "selected_count": 128, "used_axioms": ["q"], "attempts": {"32": {"szs_status": "GaveUp"}, "64": {"szs_status": "GaveUp"}, "128": {"szs_status": "Theorem"}}},
            "c": {"proved": False, "proved_k": None, "attempts": {"128": {"szs_status": "GaveUp"}}},
        }
        summary = build_cascade_summary(results, [32, 64, 128], 3)
        self.assertEqual(summary["stage_counts"], {"32": 1, "64": 0, "128": 1})
        self.assertEqual(summary["cascade_prefix_counts"], {"32": 1, "64": 1, "128": 2})
        self.assertEqual(summary["proved_count"], 2)

    def test_ten_round_union_uses_theorem_ids_not_sums(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            test_path = root / "test.json"
            test_path.write_text(json.dumps(["a", "b", "c"]), encoding="utf-8")
            for round_index, payload in (
                (1, {"a": 32, "b": 128}),
                (2, {"a": 64, "c": 128}),
            ):
                output = root / f"round_{round_index:02d}" / "cascade"
                output.mkdir(parents=True)
                results = {
                    name: {
                        "proved": name in payload,
                        "proved_k": payload.get(name),
                    }
                    for name in ("a", "b", "c")
                }
                (output / "cascade_results.json").write_text(
                    json.dumps(results), encoding="utf-8"
                )
            summary = summarize_cascade_rounds(
                work_dir=root,
                test_problems=test_path,
                k_values=[32, 64, 128],
                expected_rounds=2,
            )
        self.assertEqual(summary["best_single_count"], 2)
        self.assertEqual(summary["ten_round_cumulative_union_count"], 3)
        self.assertEqual(summary["by_k"]["32"]["ten_round_union_count"], 1)
        self.assertEqual(summary["by_k"]["128"]["ten_round_union_count"], 3)


if __name__ == "__main__":
    unittest.main()
