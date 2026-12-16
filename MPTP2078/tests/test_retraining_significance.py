import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "tools" / "retraining_significance.py"
SPEC = importlib.util.spec_from_file_location("retraining_significance", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class RetrainingSignificanceTests(unittest.TestCase):
    def test_student_t_reference_quantile(self):
        p_value = MODULE.student_t_two_sided_p(2.776445105, 4)
        self.assertAlmostEqual(p_value, 0.05, places=5)

    def test_paired_summary_has_expected_direction(self):
        summary = MODULE.summarize_paired(
            [0.90, 0.91, 0.92], [0.88, 0.885, 0.89]
        )
        self.assertGreater(summary["difference_mean"], 0.0)
        self.assertLess(summary["paired_t_two_sided_p_raw"], 0.05)
        self.assertEqual(summary["n"], 3)

    def test_cli_validates_and_writes_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            full_root = root / "full"
            ablation_root = root / "ablation"
            seeds = (0, 1, 42)
            hashes = {
                "train": "train-hash",
                "valid": "valid-hash",
                "test": "test-hash",
            }
            common_args = {
                "protocol": "legacy_v72",
                "epochs": 200,
                "batch_size": 32,
                "hidden": 256,
                "layers": 3,
                "lr": 0.001,
                "weight_decay": 0.0001,
                "lr_step": 50,
                "lr_gamma": 0.5,
                "dropout": 0.1,
                "type_dim": 16,
                "n_rules": 8,
                "variable_policy": "auto",
            }
            for offset, seed in enumerate(seeds):
                for root_dir, mode, acc, f1 in (
                    (full_root, "full", 0.90 + 0.001 * offset, 0.89 + 0.001 * offset),
                    (
                        ablation_root / "similarity_only",
                        "similarity_only",
                        0.88 - 0.001 * offset,
                        0.87 - 0.001 * offset,
                    ),
                ):
                    run_dir = root_dir / f"seed_{seed}"
                    run_dir.mkdir(parents=True)
                    args = {**common_args, "seed": seed, "ablation": mode}
                    summary = {
                        "validation_only": False,
                        "test_evaluations": 1,
                        "args": args,
                        "final_test": {"acc": acc, "f1": f1},
                    }
                    manifest = {"profile": "legacy_v72", "sha256": hashes}
                    predictions = {
                        "test_split_sha256": "test-hash",
                        "sample_index": [0, 1],
                        "y_true": [0, 1],
                        "y_pred": [0, 1],
                        "positive_score": [0.1, 0.9],
                    }
                    (run_dir / "summary.json").write_text(
                        json.dumps(summary), encoding="utf-8"
                    )
                    (run_dir / "protocol_manifest.json").write_text(
                        json.dumps(manifest), encoding="utf-8"
                    )
                    (run_dir / "test_predictions.json").write_text(
                        json.dumps(predictions), encoding="utf-8"
                    )
            output_dir = root / "output"
            subprocess.run(
                [
                    sys.executable,
                    str(MODULE_PATH),
                    "--full-results-root",
                    str(full_root),
                    "--ablation-root",
                    str(ablation_root),
                    "--output-dir",
                    str(output_dir),
                    "--modes",
                    "similarity_only",
                    "--seeds",
                    "0 1 42",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            for suffix in ("json", "csv", "md", "tex"):
                self.assertTrue(
                    (output_dir / f"retraining_significance.{suffix}").is_file()
                )
            payload = json.loads(
                (output_dir / "retraining_significance.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(payload["comparisons"][0]["seeds"], [0, 1, 42])


if __name__ == "__main__":
    unittest.main()
