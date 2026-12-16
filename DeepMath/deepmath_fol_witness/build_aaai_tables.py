import argparse
import json
import os.path as osp


def _load(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        return None


def _pct(value):
    return "-" if value is None else f"{100.0 * value:.2f}"


def _summary_cell(summary, metric):
    if not summary or metric not in summary.get("metrics", {}):
        return "-"
    item = summary["metrics"][metric]
    return (
        f"{_pct(item['mean'])} +/- {_pct(item['std'])} "
        f"[{_pct(item['ci95'][0])}, {_pct(item['ci95'][1])}]"
    )


def _ranking_cell(metrics, key):
    if not metrics:
        return "-"
    value = metrics.get("ranking", {}).get(key)
    return "-" if value is None else f"{value:.4f}"


def _atp_row(metrics, ks):
    if not metrics:
        return {str(k): "-" for k in ks}
    rows = {}
    for k in ks:
        item = metrics.get("per_k", {}).get(str(k), {})
        if not item:
            rows[str(k)] = "-"
            continue
        rows[str(k)] = {
            "solved": item.get("solved_count"),
            "evaluated": item.get("evaluated"),
            "rate": item.get("solved_rate"),
            "wilson95": item.get("solved_rate_wilson95"),
        }
    return rows


def _publication_gate(protocol, binary, ranking, atp, tuning, ks):
    notes = []
    protocol_ready = bool(protocol and protocol.get("status") == "PASS")
    if not protocol_ready:
        notes.append("protocol_audit.json is missing or not PASS")

    binary_ready = protocol_ready
    for name, payload in binary.items():
        seeds = [] if not payload else payload.get("seeds", [])
        if len(seeds) != 5 or len(set(seeds)) != 5:
            binary_ready = False
            notes.append(f"{name} does not contain five unique seeds")

    retrieval_ready = protocol_ready
    if any(ranking[name] is None for name in ("bm25", "lpwl", "fusion")):
        retrieval_ready = False
        notes.append("BM25, LPWL, and fusion ranking metrics are not all complete")
    else:
        problem_counts = {
            int(ranking[name].get("num_problems", -1))
            for name in ("bm25", "lpwl", "fusion")
        }
        candidate_recalls = {
            round(float(ranking[name].get("candidate_recall_mean", -1)), 12)
            for name in ("bm25", "lpwl", "fusion")
        }
        if len(problem_counts) != 1 or len(candidate_recalls) != 1:
            retrieval_ready = False
            notes.append("ranking methods do not cover the same fixed candidates")
    if not tuning or tuning.get("test_labels_used") is not False:
        retrieval_ready = False
        notes.append("fusion was not certified as validation-only tuning")

    atp_ready = retrieval_ready
    if any(atp[name] is None for name in ("bm25", "lpwl", "fusion")):
        atp_ready = False
        notes.append("controlled E Prover results are not all complete")
    else:
        totals = {int(atp[name].get("total_problems", -1)) for name in atp}
        topk_sets = {tuple(atp[name].get("topk", [])) for name in atp}
        if len(totals) != 1 or topk_sets != {tuple(ks)}:
            atp_ready = False
            notes.append("E Prover methods use different theorem sets or Top-K")
        for name, payload in atp.items():
            for k in ks:
                item = payload.get("per_k", {}).get(str(k), {})
                reasons = item.get("status_reasons", {})
                if reasons.get("bad_eprover_option", 0) or reasons.get(
                    "tptp_parse_error", 0
                ):
                    atp_ready = False
                    notes.append(f"{name} has E Prover option or parser errors")
                    break
    return {
        "protocol_ready": protocol_ready,
        "binary_table_ready": binary_ready,
        "retrieval_table_ready": retrieval_ready,
        "atp_table_ready": atp_ready,
        "full_paper_ready": binary_ready and retrieval_ready and atp_ready,
        "notes": sorted(set(notes)),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Build paste-ready DeepMath AAAI result tables."
    )
    parser.add_argument("--results_root", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--output_md", required=True)
    args = parser.parse_args()
    root = args.results_root
    ks = [32, 64, 128, 256, 512, 1024]

    protocol = _load(osp.join(root, "protocol_audit.json"))
    binary = {
        "Independent FOL GNN": _load(
            osp.join(root, "formula_independent", "aggregate.json")
        ),
        "CharCNN reproduction": _load(
            osp.join(root, "charcnn", "aggregate.json")
        ),
        "LPWL (ours)": _load(
            osp.join(root, "formula_exact_join", "aggregate.json")
        ),
    }
    ablations = {
        "w/o strict proof witnesses": _load(
            osp.join(root, "formula_no_strict", "aggregate.json")
        ),
        "w/o similarity relations": _load(
            osp.join(root, "formula_no_similarity", "aggregate.json")
        ),
        "w/o relation attention": _load(
            osp.join(root, "formula_no_relation_attention", "aggregate.json")
        ),
        "w/o literal witness pooling": _load(
            osp.join(root, "formula_no_literal_pool", "aggregate.json")
        ),
        "LPWL (full)": binary["LPWL (ours)"],
    }
    ranking = {
        method: _load(osp.join(root, method, "ranking_metrics.json"))
        for method in ("bm25", "lpwl", "fusion")
    }
    atp = {
        method: _load(
            osp.join(root, method, "eprover_controlled", "cascade_metrics.json")
        )
        for method in ("bm25", "lpwl", "fusion")
    }
    comparisons = {
        "binary_lpwl_vs_independent": _load(
            osp.join(root, "comparisons", "formula_exact_join_vs_independent.json")
        ),
        "binary_lpwl_vs_charcnn": _load(
            osp.join(root, "comparisons", "formula_exact_join_vs_charcnn.json")
        ),
        "ranking_lpwl_vs_bm25": _load(
            osp.join(root, "comparisons", "lpwl_vs_bm25_ranking.json")
        ),
        "ranking_fusion_vs_bm25": _load(
            osp.join(root, "comparisons", "fusion_vs_bm25_ranking.json")
        ),
        "atp_lpwl_vs_bm25": _load(
            osp.join(root, "comparisons", "eprover_lpwl_vs_bm25.json")
        ),
        "atp_fusion_vs_bm25": _load(
            osp.join(root, "comparisons", "eprover_fusion_vs_bm25.json")
        ),
        "classification_holm": _load(
            osp.join(root, "comparisons", "classification_holm.json")
        ),
        "eprover_holm": _load(
            osp.join(root, "comparisons", "eprover_holm.json")
        ),
    }
    tuning = _load(osp.join(root, "fusion", "tuning.json"))
    publication_gate = _publication_gate(
        protocol, binary, ranking, atp, tuning, ks
    )
    output = {
        "protocol_audit": protocol,
        "binary": binary,
        "ablations": ablations,
        "ranking": ranking,
        "atp": atp,
        "comparisons": comparisons,
        "fusion_tuning": tuning,
        "publication_gate": publication_gate,
        "topk": ks,
        "published_reference_only": {
            "DeepMath_2016": {
                "test_theorems_reported": 2742,
                "knn_top1024": 1786,
                "char_cnn_top1024": 1762,
                "def_cnn_top1024": 1822,
                "def_plus_char_cnn_top1024": 1862,
                "protocol_note": "E 1.9, chronological pool, 90/120 sec; source text and table disagree on 2724 vs 2742.",
            },
            "Kucik_Korovin_2018": {
                "accuracy": 0.7645,
                "protocol_note": "random pair split; not theorem-disjoint chronological retrieval",
            },
            "Crouse_2020": {
                "mizar_accuracy": 0.810,
                "train_pairs": 417763,
                "dev_pairs": 51877,
                "test_pairs": 52880,
                "protocol_note": "80/10/10 theorem split; exact split IDs not recovered in this package",
            },
            "FormulaNet": {
                "holstep_accuracy": 0.903,
                "protocol_note": "HolStep, not DeepMath/Mizar40",
            },
            "DeepMath_readme": {
                "count_baseline_accuracy": 0.7175,
                "protocol_note": "official repository diagnostic baseline",
            },
        },
    }
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)

    lines = [
        "# DeepMath/Mizar40 AAAI experiment tables",
        "",
        "All values are generated from the local result directory. A dash means the corresponding run has not completed.",
        "",
        "## Protocol status",
        "",
        f"- Audit status: **{(protocol or {}).get('status', 'NOT_RUN')}**",
        f"- Full paper-ready gate: **{'PASS' if publication_gate['full_paper_ready'] else 'NOT READY'}**",
        f"- Binary / retrieval / ATP ready: **{publication_gate['binary_table_ready']} / {publication_gate['retrieval_table_ready']} / {publication_gate['atp_table_ready']}**",
        "- Input representation: original first-order formulas; no clausification is used by LPWL training or reranking.",
        "- Binary task: theorem-disjoint 80/10/10 split, five seeds, official balanced hard negatives, unweighted two-class cross-entropy only, validation-ACC checkpoint selection.",
        "- Retrieval/ATP task: chronological Mizar40 prefix, BM25 Top-2048 candidate generation without positive injection, then fixed-candidate reranking.",
        "- ATP Top-K values are solved counts, not percentages; each method uses the same theorem set, E binary, strategy and timeout.",
        "",
        "## Table 1. Pairwise binary classification",
        "",
        "| Method | ACC mean +/- SD [95% CI] | F1 mean +/- SD [95% CI] | Recall | Precision | MCC | AUROC | AUPRC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, payload in binary.items():
        lines.append(
            "| "
            + name
            + " | "
            + " | ".join(
                _summary_cell(payload, metric)
                for metric in (
                    "acc", "f1", "recall", "precision", "mcc",
                    "auc_roc", "average_precision",
                )
            )
            + " |"
        )
    lines += [
        "",
        "## Table 2. Optional DeepMath ablation",
        "",
        "This table is populated only when `RUN_ABLATIONS=1`; the planned main ablation remains on MPTP2078.",
        "",
        "| Variant | ACC mean +/- SD [95% CI] | F1 mean +/- SD [95% CI] | MRR | Recall@128 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, payload in ablations.items():
        lines.append(
            f"| {name} | {_summary_cell(payload, 'acc')} | "
            f"{_summary_cell(payload, 'f1')} | {_summary_cell(payload, 'mrr')} | "
            f"{_summary_cell(payload, 'recall@128')} |"
        )
    lines += [
        "",
        "## Table 3. Chronological retrieval quality",
        "",
        "| Method | MRR | NDCG | Recall@32 | Recall@64 | Recall@128 | Recall@256 | Recall@512 | Recall@1024 | Candidate Recall@2048 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("bm25", "lpwl", "fusion"):
        metrics = ranking[name]
        candidate = "-"
        if metrics:
            candidate_value = metrics.get("candidate_recall_mean")
            candidate = "-" if candidate_value is None else f"{candidate_value:.4f}"
        lines.append(
            f"| {name.upper()} | "
            + " | ".join(
                _ranking_cell(metrics, key)
                for key in (
                    "mrr", "ndcg", "recall@32", "recall@64", "recall@128",
                    "recall@256", "recall@512", "recall@1024",
                )
            )
            + f" | {candidate} |"
        )
    lines += [
        "",
        "## Table 4. E Prover success under the controlled protocol",
        "",
        "Counts are `solved / evaluated`; Wilson intervals are retained in the JSON artifact. The union column is the number solved at any tested K.",
        "",
        "| Method | Top-32 | Top-64 | Top-128 | Top-256 | Top-512 | Top-1024 | Union |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("bm25", "lpwl", "fusion"):
        values = _atp_row(atp[name], ks)
        cells = []
        for k in ks:
            item = values[str(k)]
            cells.append(
                "-" if item == "-" else f"{item['solved']} / {item['evaluated']}"
            )
        union = "-" if not atp[name] else str(atp[name].get("proved_count", "-"))
        lines.append(f"| {name.upper()} | " + " | ".join(cells) + f" | {union} |")
    lines += [
        "",
        "## Table 5. Published reference numbers (not strict head-to-head)",
        "",
        "| Work | Dataset/task | Reported result | Why it is reference-only here |",
        "|---|---|---:|---|",
        "| Alemi et al. (2016) DeepMath | Mizar40 ATP | 1,862 / 2,742 at Top-1024 (67.9%) | E 1.9, original chronology and 90/120-second budget; source text/table test-count inconsistency |",
        "| Kucik & Korovin (2018) | DeepMath pair classification | 76.45% ACC | Random pair split, not theorem-disjoint |",
        "| Crouse et al. (2020) | Mizar pair classification | 81.0% ACC | Published split IDs and preprocessing are not reproduced byte-for-byte |",
        "| Wang et al. (2017) FormulaNet | HolStep | 90.3% ACC | Different formalism and task |",
        "| Holden & Korovin (2023) | Extended DeepMath online ATP | +17.7% over their baseline | Extended/merged problems and iProver 10-second protocol |",
        "",
        "## Statistical files",
        "",
        "- `comparisons/formula_exact_join_vs_independent.json`: paired comparison against the same-protocol graph baseline.",
        "- `comparisons/formula_exact_join_vs_charcnn.json`: exact McNemar plus paired theorem bootstrap.",
        "- `comparisons/eprover_*_vs_bm25.json`: paired McNemar and paired bootstrap at each K.",
        "- `comparisons/classification_holm.json` and `comparisons/eprover_holm.json`: Holm family-wise correction across declared comparison families.",
        "- `protocol_audit.json`: split, chronology, candidate leakage, and SHA-256 checks.",
    ]
    with open(args.output_md, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    print(f"[report] json={args.output_json} md={args.output_md}")


if __name__ == "__main__":
    main()
