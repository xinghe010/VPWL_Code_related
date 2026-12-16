import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "tools" / "ablation_significance.py"
SPEC = importlib.util.spec_from_file_location("ablation_significance", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class AblationSignificanceTests(unittest.TestCase):
    def test_exact_mcnemar_is_symmetric(self):
        self.assertAlmostEqual(
            MODULE.exact_mcnemar_p(7, 2), MODULE.exact_mcnemar_p(2, 7)
        )
        self.assertEqual(MODULE.exact_mcnemar_p(0, 0), 1.0)
        self.assertTrue(0.0 <= MODULE.exact_mcnemar_p(4000, 3000) <= 1.0)

    def test_holm_adjustment_is_monotone_in_rank(self):
        raw = [0.04, 0.001, 0.02]
        adjusted = MODULE.holm_adjust(raw)
        ranked = sorted(zip(raw, adjusted))
        self.assertLessEqual(ranked[0][1], ranked[1][1])
        self.assertLessEqual(ranked[1][1], ranked[2][1])
        self.assertTrue(
            all(value >= source for source, value in zip(raw, adjusted))
        )

    def test_clustered_resampling_detects_clear_difference(self):
        cluster_ids = ["a", "a", "b", "b", "c", "c", "d", "d"]
        y_true = np.asarray([0, 1, 0, 1, 0, 1, 0, 1])
        full_pred = y_true.copy()
        ablated_pred = 1 - y_true
        _, full_rows = MODULE.cluster_counts(cluster_ids, y_true, full_pred)
        _, ablated_rows = MODULE.cluster_counts(cluster_ids, y_true, ablated_pred)
        low, high = MODULE.clustered_bootstrap_ci(
            full_rows, ablated_rows, "acc", samples=500, seed=7
        )
        p_value = MODULE.clustered_randomization_p(
            full_rows, ablated_rows, "acc", samples=1000, seed=7
        )
        self.assertGreater(low, 0.0)
        self.assertEqual(high, 1.0)
        self.assertLess(p_value, 0.2)

    def test_prediction_loader_accepts_positive_score(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "predictions.json"
            path.write_text(
                json.dumps(
                    {
                        "test_split_sha256": "abc",
                        "sample_index": [0, 1],
                        "y_true": [0, 1],
                        "y_pred": [0, 1],
                        "positive_score": [0.1, 0.9],
                    }
                ),
                encoding="utf-8",
            )
            loaded = MODULE.load_prediction(path)
            self.assertEqual(loaded["split_hash"], "abc")
            self.assertEqual(loaded["scores"].tolist(), [0.1, 0.9])

    def test_cli_writes_all_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_root = root / "data"
            test_dir = data_root / "test" / "raw"
            full_dir = root / "full" / "seed_42"
            ablation_dir = root / "abl" / "similarity_only" / "seed_42"
            output_dir = root / "out"
            test_dir.mkdir(parents=True)
            full_dir.mkdir(parents=True)
            ablation_dir.mkdir(parents=True)
            pairs = [
                ["c1", "p1", 0],
                ["c1", "p2", 1],
                ["c2", "p3", 0],
                ["c2", "p4", 1],
                ["c3", "p5", 0],
                ["c3", "p6", 1],
            ]
            (test_dir / "test.json").write_text(
                json.dumps(pairs), encoding="utf-8"
            )
            common = {
                "test_split_sha256": "fixture",
                "sample_index": list(range(6)),
                "y_true": [0, 1, 0, 1, 0, 1],
            }
            full = {
                **common,
                "y_pred": [0, 1, 0, 1, 0, 1],
                "positive_score": [0.1, 0.9, 0.2, 0.8, 0.3, 0.7],
            }
            ablated = {
                **common,
                "y_pred": [1, 1, 0, 0, 1, 1],
                "positive_score": [0.6, 0.8, 0.2, 0.4, 0.6, 0.7],
            }
            (full_dir / "test_predictions.json").write_text(
                json.dumps(full), encoding="utf-8"
            )
            (ablation_dir / "test_predictions.json").write_text(
                json.dumps(ablated), encoding="utf-8"
            )
            command = [
                sys.executable,
                str(MODULE_PATH),
                "--ablation-root",
                str(root / "abl"),
                "--full-results-root",
                str(root / "full"),
                "--data-root",
                str(data_root),
                "--output-dir",
                str(output_dir),
                "--modes",
                "similarity_only",
                "--bootstrap-samples",
                "200",
                "--permutation-samples",
                "200",
            ]
            subprocess.run(command, check=True, capture_output=True, text=True)
            for suffix in ("json", "csv", "md", "tex"):
                self.assertTrue(
                    (output_dir / f"ablation_significance.{suffix}").is_file()
                )


if __name__ == "__main__":
    unittest.main()
