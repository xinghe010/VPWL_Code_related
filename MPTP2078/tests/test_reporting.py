import json
import os
import sys
import tempfile
import unittest
from unittest import mock

from tools.aggregate_runs import main as aggregate_main
from tools.compare_predictions import exact_mcnemar_p
from tools.paired_significance import (
    compare_prediction_roots,
    exact_sign_flip_p,
    holm_adjust,
)


class ReportingTest(unittest.TestCase):
    def test_exact_mcnemar(self):
        self.assertAlmostEqual(exact_mcnemar_p(0, 4), 0.125)
        self.assertAlmostEqual(exact_mcnemar_p(3, 3), 1.0)

    def test_exact_seed_sign_flip_resolution(self):
        self.assertAlmostEqual(exact_sign_flip_p([1, 1, 1, 1, 1]), 0.0625)
        self.assertAlmostEqual(exact_sign_flip_p([1, -1, 1, -1, 0]), 1.0)
        self.assertEqual(holm_adjust([0.01, 0.04, 0.2]), [0.03, 0.08, 0.2])

    def test_strict_paired_prediction_comparison(self):
        with tempfile.TemporaryDirectory() as root:
            ours_root = os.path.join(root, "ours")
            baseline_root = os.path.join(root, "baseline")
            for result_root, prediction, scores in (
                (ours_root, [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]),
                (baseline_root, [0, 1, 0, 1], [0.1, 0.8, 0.2, 0.9]),
            ):
                for seed in (0, 1):
                    run_dir = os.path.join(result_root, f"seed_{seed}")
                    os.makedirs(run_dir)
                    with open(
                        os.path.join(run_dir, "summary.json"),
                        "w",
                        encoding="utf-8",
                    ) as handle:
                        json.dump(
                            {"validation_only": False, "test_evaluations": 1},
                            handle,
                        )
                    with open(
                        os.path.join(run_dir, "protocol_manifest.json"),
                        "w",
                        encoding="utf-8",
                    ) as handle:
                        json.dump(
                            {
                                "profile": "legacy_v72",
                                "sha256": {
                                    "train": "train-hash",
                                    "valid": "valid-hash",
                                    "test": "test-hash",
                                },
                            },
                            handle,
                        )
                    with open(
                        os.path.join(run_dir, "test_predictions.json"),
                        "w",
                        encoding="utf-8",
                    ) as handle:
                        json.dump(
                            {
                                "test_split_sha256": "test-hash",
                                "sample_index": [0, 1, 2, 3],
                                "y_true": [0, 0, 1, 1],
                                "y_pred": prediction,
                                "positive_score": scores,
                            },
                            handle,
                        )
            result = compare_prediction_roots(
                ours_root,
                baseline_root,
                seeds=(0, 1),
                bootstrap_samples=100,
                permutation_samples=100,
            )
            self.assertAlmostEqual(result["ensemble"]["acc_difference"], 0.5)
            self.assertAlmostEqual(
                result["ensemble"]["exact_two_sided_mcnemar_p"], 0.5
            )

    def test_five_seed_aggregate_files(self):
        seeds = [0, 1, 42, 123, 2025]
        with tempfile.TemporaryDirectory() as root:
            for offset, seed in enumerate(seeds):
                run_dir = os.path.join(root, f"seed_{seed}")
                os.makedirs(run_dir)
                value = 0.88 + 0.001 * offset
                payload = {
                    "model": "LPWL test fixture",
                    "method_contract": {},
                    "comparability": "historical_v72_only_external_atwgnns_reference",
                    "protocol_profile": "legacy_v72",
                    "args": {
                        "seed": seed,
                        "results_dir": root,
                        "tag": f"seed{seed}",
                        "device": "cpu",
                        "epochs": 2,
                    },
                    "best_epoch_zero_based": 1,
                    "test_evaluations": 1,
                    "frozen_method_sha256": {"model.py": "fixture"},
                    "final_test": {
                        "acc": value,
                        "precision": value,
                        "recall": value,
                        "specificity": value,
                        "f1": value,
                        "balanced_acc": value,
                        "mcc": value,
                        "auroc": value,
                        "auprc": value,
                    },
                }
                with open(
                    os.path.join(run_dir, "summary.json"), "w", encoding="utf-8"
                ) as handle:
                    json.dump(payload, handle)

            argv = [
                "aggregate_runs.py",
                "--results_dir",
                root,
                "--expected_seeds",
                "0,1,42,123,2025",
            ]
            with mock.patch.object(sys, "argv", argv):
                aggregate_main()
            aggregate_dir = os.path.join(root, "aggregate")
            self.assertTrue(os.path.isfile(os.path.join(aggregate_dir, "aggregate.json")))
            self.assertTrue(os.path.isfile(os.path.join(aggregate_dir, "paper_table.md")))
            with open(
                os.path.join(aggregate_dir, "aggregate.json"), encoding="utf-8"
            ) as handle:
                result = json.load(handle)
            self.assertEqual(result["n_independent_runs"], 5)
            self.assertFalse(result["strict_atwgnns_comparable"])


if __name__ == "__main__":
    unittest.main()
