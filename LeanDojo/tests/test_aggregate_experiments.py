import json
import os
import tempfile
import unittest

from lean_witness_v1.aggregate_experiments import (
    collect_efficiency,
    collect_retrieval_metrics,
)


def write(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)


class AggregateExperimentsTest(unittest.TestCase):
    def test_collects_seed_metrics_and_efficiency(self):
        with tempfile.TemporaryDirectory() as root:
            write(
                os.path.join(
                    root,
                    "random",
                    "retrieval",
                    "tensor_r32",
                    "seed_42_fused_metrics.json",
                ),
                {"overall": {"recall@1": 0.2, "mrr": 0.3}},
            )
            write(
                os.path.join(
                    root,
                    "random",
                    "models",
                    "tensor_r32",
                    "seed_42",
                    "tensor_r32_s42_summary.json",
                ),
                {
                    "history": {"train": [{"seconds": 10}, {"seconds": 14}]},
                    "peak_gpu_memory_mb": 1234,
                    "trainable_parameter_count": 99,
                },
            )
            retrieval = collect_retrieval_metrics(root, "random", "tensor_r32")
            efficiency = collect_efficiency(root, "tensor_r32")
            self.assertEqual(retrieval["seeds"], 1)
            self.assertEqual(retrieval["metrics"]["recall@1"]["mean"], 0.2)
            self.assertEqual(efficiency["seconds_per_epoch"]["mean"], 12.0)
            self.assertEqual(efficiency["peak_gpu_memory_mb"]["mean"], 1234.0)


if __name__ == "__main__":
    unittest.main()
