import json
import tempfile
import unittest
from pathlib import Path

from eprover_experiment.summarize import summarize_rounds


def _result(proved_by_k):
    return {
        "conjecture_name": "goal",
        "k_results": {
            str(k): {"proved": proved}
            for k, proved in proved_by_k.items()
        },
    }


class SummaryTest(unittest.TestCase):
    def test_best_single_and_union_are_not_summed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            test_path = root / "test.json"
            test_path.write_text(json.dumps(["a", "b", "c"]), encoding="utf-8")
            round_1 = root / "round_01" / "fixed_k"
            round_2 = root / "round_02" / "fixed_k"
            round_1.mkdir(parents=True)
            round_2.mkdir(parents=True)
            (round_1 / "evaluation_results.json").write_text(
                json.dumps(
                    {
                        "a": _result({64: True, 128: False}),
                        "b": _result({64: False, 128: True}),
                        "c": _result({64: False, 128: False}),
                    }
                ),
                encoding="utf-8",
            )
            (round_2 / "evaluation_results.json").write_text(
                json.dumps(
                    {
                        "a": _result({64: True, 128: False}),
                        "b": _result({64: True, 128: False}),
                        "c": _result({64: False, 128: True}),
                    }
                ),
                encoding="utf-8",
            )
            summary = summarize_rounds(
                work_dir=root,
                test_problems=test_path,
                k_values=[64, 128],
                expected_rounds=2,
            )
        self.assertEqual(summary["by_k"]["64"]["best_single_count"], 2)
        self.assertEqual(summary["by_k"]["64"]["best_single_round"], 2)
        self.assertEqual(summary["by_k"]["64"]["cumulative_union_count"], 2)
        self.assertEqual(summary["by_k"]["128"]["best_single_count"], 1)
        self.assertEqual(summary["by_k"]["128"]["cumulative_union_count"], 2)
        self.assertEqual(summary["all_round_all_k_union_count"], 3)


if __name__ == "__main__":
    unittest.main()

