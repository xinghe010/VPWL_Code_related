import json
import tempfile
import unittest
from pathlib import Path

from tools.report_unseen_conjecture import build_report


class UnseenReportTest(unittest.TestCase):
    def test_paper_outputs_are_created(self):
        with tempfile.TemporaryDirectory() as root_text:
            root = Path(root_text)
            split = root / "split.json"
            split.write_text(
                json.dumps(
                    {
                        "split_stats": {
                            name: {
                                "conjectures": 2,
                                "pairs": 4,
                                "positive": 2,
                                "negative": 2,
                                "positive_rate": 0.5,
                            }
                            for name in ("train", "valid", "test")
                        }
                    }
                ),
                encoding="utf-8",
            )
            interval = {"low": 0.7, "high": 0.9}
            ranking = {
                "scope": "full chainy candidate ranking truncated at exported depth",
                "depth": 1024,
                "mrr_at_depth": 0.8,
                "by_k": {
                    "32": {
                        "macro_ndcg": 0.7,
                        "macro_recall": 0.6,
                        "query_hit_rate": 0.9,
                    }
                },
            }
            metrics = root / "metrics.json"
            metrics.write_text(
                json.dumps(
                    {
                        "classification": {
                            "acc": 0.8,
                            "f1": 0.79,
                            "auroc": 0.88,
                            "auprc": 0.87,
                        },
                        "classification_cluster_bootstrap": {
                            "acc": interval,
                            "f1": interval,
                        },
                        "sampled_pair_ranking": ranking,
                        "sampled_pair_ranking_cluster_bootstrap": {
                            "ci95": {"mrr_at_depth": interval}
                        },
                        "full_candidate_ranking": ranking,
                        "full_candidate_ranking_cluster_bootstrap": {
                            "ci95": {"mrr_at_depth": interval}
                        },
                    }
                ),
                encoding="utf-8",
            )
            training = root / "training.json"
            training.write_text(
                json.dumps(
                    {
                        "protocol_profile": "conjecture_disjoint",
                        "ablation": "full",
                        "test_evaluations": 1,
                        "args": {"seed": 42, "epochs": 200},
                    }
                ),
                encoding="utf-8",
            )
            atp = root / "atp.json"
            atp.write_text(
                json.dumps(
                    {
                        "total_expected": 2,
                        "union_across_k_count": 2,
                        "by_k": {
                            "32": {
                                "solved_count": 1,
                                "solved_rate": 0.5,
                                "wilson95_low": 0.1,
                                "wilson95_high": 0.9,
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            output = root / "output"
            summary = build_report(
                split,
                metrics,
                output,
                atp_summary=atp,
                training_summary=training,
            )
            self.assertIn("seed 42", summary["paper_ready_statement"])
            for name in (
                "PAPER_REPORT.md",
                "paper_summary.json",
                "paper_classification_ranking.csv",
                "paper_classification_ranking.tex",
                "paper_atp_topk.csv",
                "paper_atp_topk.tex",
            ):
                self.assertTrue((output / name).is_file(), name)
            self.assertIn("\\begin{tabular}", (output / "paper_atp_topk.tex").read_text())


if __name__ == "__main__":
    unittest.main()
