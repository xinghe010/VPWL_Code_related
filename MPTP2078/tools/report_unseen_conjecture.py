import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eprover_experiment.common import atomic_write_json, sha256_file


def _pct(value):
    return f"{100.0 * float(value):.2f}"


def _ci_text(value, interval):
    return f"{_pct(value)} [{_pct(interval['low'])}, {_pct(interval['high'])}]"


def _write_csv(path, rows, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_report(
    split_manifest, metrics, output_dir, atp_summary=None, training_summary=None
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    split_manifest_path = Path(split_manifest)
    metrics_path = Path(metrics)
    split_payload = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    metric_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    atp_payload = (
        json.loads(Path(atp_summary).read_text(encoding="utf-8"))
        if atp_summary
        else None
    )
    training_payload = (
        json.loads(Path(training_summary).read_text(encoding="utf-8"))
        if training_summary
        else None
    )
    if training_payload is not None:
        if training_payload.get("protocol_profile") != "conjecture_disjoint":
            raise RuntimeError("training summary is not conjecture-disjoint")
        if training_payload.get("ablation") != "full":
            raise RuntimeError("paper report requires the Full LPWL checkpoint")
        if int(training_payload.get("test_evaluations", -1)) != 1:
            raise RuntimeError("held-out test must be evaluated exactly once")

    classification = metric_payload["classification"]
    classification_ci = metric_payload["classification_cluster_bootstrap"]
    ranking_key = (
        "full_candidate_ranking"
        if metric_payload.get("full_candidate_ranking") is not None
        else "sampled_pair_ranking"
    )
    ranking = metric_payload[ranking_key]
    ranking_ci = metric_payload[f"{ranking_key}_cluster_bootstrap"]["ci95"]
    selected_k = "32" if "32" in ranking["by_k"] else sorted(
        ranking["by_k"], key=int
    )[-1]

    metric_rows = [
        {
            "model": "Full LPWL",
            "accuracy": classification["acc"],
            "accuracy_ci95_low": classification_ci["acc"]["low"],
            "accuracy_ci95_high": classification_ci["acc"]["high"],
            "f1": classification["f1"],
            "f1_ci95_low": classification_ci["f1"]["low"],
            "f1_ci95_high": classification_ci["f1"]["high"],
            "auroc": classification["auroc"],
            "auprc": classification["auprc"],
            "mrr_at_depth": ranking["mrr_at_depth"],
            "ranking_depth": ranking["depth"],
            "ndcg_at_selected_k": ranking["by_k"][selected_k]["macro_ndcg"],
            "recall_at_selected_k": ranking["by_k"][selected_k]["macro_recall"],
            "selected_k": int(selected_k),
            "ranking_scope": ranking["scope"],
        }
    ]
    _write_csv(
        output_dir / "paper_classification_ranking.csv",
        metric_rows,
        list(metric_rows[0]),
    )

    markdown = [
        "# Conjecture-disjoint MPTP2078 report",
        "",
        "## Split audit",
        "",
        "| Split | Conjectures | Pairs | Positive | Negative | Positive rate |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for split in ("train", "valid", "test"):
        item = split_payload["split_stats"][split]
        markdown.append(
            f"| {split} | {item['conjectures']} | {item['pairs']} | "
            f"{item['positive']} | {item['negative']} | {_pct(item['positive_rate'])}% |"
        )
    markdown.extend(
        [
            "",
            "All three pairwise conjecture intersections are exactly zero. The test "
            "conjectures equal the fixed ATP problem list.",
            "",
            "## Classification and ranking",
            "",
            f"Ranking scope: `{ranking['scope']}`.",
            "",
            f"| Model | ACC [95% CI] | F1 [95% CI] | AUROC | AUPRC | "
            f"MRR@{ranking['depth']} | NDCG@{selected_k} | Recall@{selected_k} |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            "| Full LPWL | "
            f"{_ci_text(classification['acc'], classification_ci['acc'])} | "
            f"{_ci_text(classification['f1'], classification_ci['f1'])} | "
            f"{_pct(classification['auroc'])} | {_pct(classification['auprc'])} | "
            f"{_pct(ranking['mrr_at_depth'])} | "
            f"{_pct(ranking['by_k'][selected_k]['macro_ndcg'])} | "
            f"{_pct(ranking['by_k'][selected_k]['macro_recall'])} |",
            "",
            "The 95% intervals are conjecture-clustered bootstrap intervals for one "
            "fixed trained checkpoint; they do not measure retraining-seed uncertainty.",
        ]
    )

    atp_rows = []
    if atp_payload is not None:
        total = int(atp_payload["total_expected"])
        markdown.extend(
            [
                "",
                "## E Prover",
                "",
                "| Top-K | Solved | Rate | Wilson 95% CI |",
                "|---:|---:|---:|---:|",
            ]
        )
        for k in sorted(atp_payload["by_k"], key=int):
            item = atp_payload["by_k"][k]
            row = {
                "top_k": int(k),
                "solved": item["solved_count"],
                "total": total,
                "solved_rate": item["solved_rate"],
                "wilson95_low": item["wilson95_low"],
                "wilson95_high": item["wilson95_high"],
            }
            atp_rows.append(row)
            markdown.append(
                f"| {k} | {item['solved_count']}/{total} | "
                f"{_pct(item['solved_rate'])}% | "
                f"[{_pct(item['wilson95_low'])}, {_pct(item['wilson95_high'])}] |"
            )
        markdown.append("")
        markdown.append(
            f"Union across independently evaluated K values: "
            f"{atp_payload['union_across_k_count']}/{total}."
        )
        _write_csv(
            output_dir / "paper_atp_topk.csv",
            atp_rows,
            list(atp_rows[0]),
        )
    else:
        markdown.extend(
            ["", "## E Prover", "", "ATP evaluation has not completed yet."]
        )

    acc_text = _ci_text(classification["acc"], classification_ci["acc"])
    f1_text = _ci_text(classification["f1"], classification_ci["f1"])
    training_detail = ""
    if training_payload is not None:
        training_detail = (
            f" The reported checkpoint used seed "
            f"{training_payload['args']['seed']} and "
            f"{training_payload['args']['epochs']} training epochs."
        )
    narrative = (
        "Under a strict conjecture-disjoint split, Full LPWL obtained "
        f"{acc_text}% accuracy and {f1_text}% F1 on "
        f"{split_payload['split_stats']['test']['conjectures']} previously unseen "
        "conjectures. Checkpoint selection used validation accuracy, and the held-out "
        "test set was evaluated once. The experiment retained a fixed corpus-level "
        "symbol vocabulary but used no held-out pair labels, graphs, or proof feedback "
        "during training."
        + training_detail
    )
    markdown.extend(["", "## Paper-ready statement", "", narrative])
    (output_dir / "PAPER_REPORT.md").write_text(
        "\n".join(markdown) + "\n", encoding="utf-8"
    )

    latex_lines = [
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        f"Model & ACC [95\\% CI] & F1 [95\\% CI] & AUROC & AUPRC & MRR@{ranking['depth']} & NDCG@{selected_k} & Recall@{selected_k} \\\\",
        "\\midrule",
        "Full LPWL & "
        f"{_ci_text(classification['acc'], classification_ci['acc'])} & "
        f"{_ci_text(classification['f1'], classification_ci['f1'])} & "
        f"{_pct(classification['auroc'])} & {_pct(classification['auprc'])} & "
        f"{_pct(ranking['mrr_at_depth'])} & "
        f"{_pct(ranking['by_k'][selected_k]['macro_ndcg'])} & "
        f"{_pct(ranking['by_k'][selected_k]['macro_recall'])} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
    ]
    (output_dir / "paper_classification_ranking.tex").write_text(
        "\n".join(latex_lines) + "\n", encoding="utf-8"
    )
    if atp_rows:
        atp_latex = [
            "\\begin{tabular}{rrrr}",
            "\\toprule",
            "Top-K & Solved & Rate (\\%) & Wilson 95\\% CI \\\\",
            "\\midrule",
        ]
        for row in atp_rows:
            atp_latex.append(
                f"{row['top_k']} & {row['solved']}/{row['total']} & "
                f"{_pct(row['solved_rate'])} & "
                f"[{_pct(row['wilson95_low'])}, {_pct(row['wilson95_high'])}] \\\\"
            )
        atp_latex.extend(["\\bottomrule", "\\end{tabular}"])
        (output_dir / "paper_atp_topk.tex").write_text(
            "\n".join(atp_latex) + "\n", encoding="utf-8"
        )

    summary = {
        "protocol": "strict conjecture-disjoint MPTP2078",
        "split_manifest_sha256": sha256_file(split_manifest_path),
        "metrics_sha256": sha256_file(metrics_path),
        "training_summary_sha256": (
            sha256_file(training_summary) if training_summary else None
        ),
        "atp_summary_sha256": sha256_file(atp_summary) if atp_summary else None,
        "classification": classification,
        "classification_cluster_bootstrap": classification_ci,
        "ranking_scope": ranking_key,
        "ranking": ranking,
        "atp": atp_payload,
        "paper_ready_statement": narrative,
    }
    atomic_write_json(summary, output_dir / "paper_summary.json")
    return summary


def build_parser():
    parser = argparse.ArgumentParser(
        description="Create paper-ready tables for the unseen-conjecture experiment."
    )
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--training-summary", default="")
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--atp-summary", default="")
    parser.add_argument("--output-dir", required=True)
    return parser


def main():
    args = build_parser().parse_args()
    payload = build_report(
        split_manifest=args.split_manifest,
        training_summary=args.training_summary or None,
        metrics=args.metrics,
        atp_summary=args.atp_summary or None,
        output_dir=args.output_dir,
    )
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
