"""Paired, conjecture-clustered significance tests for LPWL ablations.

This analysis is intentionally separate from model training.  It compares saved
test predictions from the full model and matched ablations on the identical
MPTP2078 test order.  Resampling and randomization use conjectures as clusters,
because several premise pairs can share the same conjecture.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


DEFAULT_MODES = (
    "no_cross_attention",
    "no_edge_type",
    "no_structured_alignment",
    "no_literal_pool",
    "proof_witness_only",
    "similarity_only",
)

DISPLAY_NAMES = {
    "no_cross_attention": "w/o Cross-Attention",
    "no_edge_type": "w/o Edge-Type Encoding",
    "no_structured_alignment": "w/o Structured Alignment",
    "no_literal_pool": "w/o Literal-Witness Pooling",
    "proof_witness_only": "Proof-Witness Only",
    "similarity_only": "Similarity Only",
    "no_cross_graph": "w/o Cross-Graph Relations",
}

T_CRITICAL_975 = {
    1: 12.706204736,
    2: 4.30265273,
    3: 3.182446305,
    4: 2.776445105,
    5: 2.570581836,
    6: 2.446911851,
    7: 2.364624252,
    8: 2.306004135,
    9: 2.262157163,
    10: 2.228138852,
}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_pairs(path: Path):
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    try:
        payload = json.loads(text)
        if isinstance(payload, list):
            return payload
    except json.JSONDecodeError:
        pass
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def resolve_test_path(data_root: Path) -> Path:
    candidates = (
        data_root / "test" / "raw" / "test.json",
        data_root / "test.json",
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "cannot locate test.json under data root; checked: "
        + ", ".join(str(path) for path in candidates)
    )


def load_prediction(path: Path):
    payload = load_json(path)
    required = ("y_true", "y_pred")
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"{path} is missing fields: {missing}")
    y_true = np.asarray(payload["y_true"], dtype=np.int64)
    y_pred = np.asarray(payload["y_pred"], dtype=np.int64)
    score_values = payload.get("positive_score", payload.get("scores"))
    scores = (
        np.asarray(score_values, dtype=np.float64)
        if score_values is not None
        else None
    )
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError(f"invalid prediction lengths in {path}")
    if scores is not None and len(scores) != len(y_true):
        raise ValueError(f"score length differs in {path}")
    if not np.isin(y_true, (0, 1)).all() or not np.isin(y_pred, (0, 1)).all():
        raise ValueError(f"non-binary labels or predictions in {path}")
    sample_index = payload.get("sample_index")
    if sample_index is not None and sample_index != list(range(len(y_true))):
        raise ValueError(f"non-canonical sample order in {path}")
    return {
        "path": str(path.resolve()),
        "split_hash": payload.get("test_split_sha256"),
        "y_true": y_true,
        "y_pred": y_pred,
        "scores": scores,
    }


def check_matched(full, ablated):
    if not np.array_equal(full["y_true"], ablated["y_true"]):
        raise ValueError("full and ablation labels/order differ")
    full_hash = full.get("split_hash")
    ablated_hash = ablated.get("split_hash")
    if full_hash and ablated_hash and full_hash != ablated_hash:
        raise ValueError("full and ablation test split hashes differ")


def exact_mcnemar_p(full_only: int, ablated_only: int) -> float:
    discordant = int(full_only) + int(ablated_only)
    if discordant == 0:
        return 1.0
    tail = min(int(full_only), int(ablated_only))
    log_terms = [
        math.lgamma(discordant + 1)
        - math.lgamma(value + 1)
        - math.lgamma(discordant - value + 1)
        - discordant * math.log(2.0)
        for value in range(tail + 1)
    ]
    largest = max(log_terms)
    log_tail = largest + math.log(
        sum(math.exp(value - largest) for value in log_terms)
    )
    return min(1.0, 2.0 * math.exp(log_tail))


def holm_adjust(values):
    values = [float(value) for value in values]
    order = sorted(range(len(values)), key=values.__getitem__)
    adjusted = [0.0] * len(values)
    running = 0.0
    total = len(values)
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (total - rank) * values[index]))
        adjusted[index] = running
    return adjusted


def f1_from_counts(tp, fp, fn):
    denominator = 2.0 * tp + fp + fn
    return np.divide(
        2.0 * tp,
        denominator,
        out=np.zeros_like(np.asarray(denominator, dtype=np.float64)),
        where=np.asarray(denominator) != 0,
    )


def _average_ranks(values):
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    return ranks


def binary_metrics(y_true, y_pred, scores=None):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = float(f1_from_counts(tp, fp, fn))
    result = {
        "n": int(len(y_true)),
        "acc": (tp + tn) / len(y_true),
        "f1": f1,
        "recall": recall,
        "precision": precision,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }
    if scores is not None:
        scores = np.asarray(scores, dtype=np.float64)
        positives = int(np.sum(y_true == 1))
        negatives = int(np.sum(y_true == 0))
        ranks = _average_ranks(scores)
        rank_sum = float(np.sum(ranks[y_true == 1]))
        result["auroc"] = (
            (rank_sum - positives * (positives + 1) / 2.0)
            / (positives * negatives)
            if positives and negatives
            else None
        )
        order = np.argsort(-scores, kind="mergesort")
        ordered_y = y_true[order]
        cumulative_tp = np.cumsum(ordered_y == 1)
        positive_positions = np.flatnonzero(ordered_y == 1)
        result["auprc"] = (
            float(
                np.mean(
                    cumulative_tp[positive_positions] / (positive_positions + 1)
                )
            )
            if positives
            else None
        )
    else:
        result["auroc"] = None
        result["auprc"] = None
    return result


def cluster_counts(cluster_ids, y_true, y_pred):
    unique, inverse = np.unique(np.asarray(cluster_ids, dtype=str), return_inverse=True)
    count = len(unique)
    rows = np.zeros((count, 5), dtype=np.int64)
    rows[:, 0] = np.bincount(inverse, minlength=count)
    rows[:, 1] = np.bincount(
        inverse, weights=(y_pred == y_true), minlength=count
    ).astype(np.int64)
    rows[:, 2] = np.bincount(
        inverse, weights=((y_true == 1) & (y_pred == 1)), minlength=count
    ).astype(np.int64)
    rows[:, 3] = np.bincount(
        inverse, weights=((y_true == 0) & (y_pred == 1)), minlength=count
    ).astype(np.int64)
    rows[:, 4] = np.bincount(
        inverse, weights=((y_true == 1) & (y_pred == 0)), minlength=count
    ).astype(np.int64)
    return unique, rows


def _metric_from_rows(rows, metric):
    rows = np.asarray(rows)
    if metric == "acc":
        return rows[..., 1] / rows[..., 0]
    if metric == "f1":
        return f1_from_counts(rows[..., 2], rows[..., 3], rows[..., 4])
    raise ValueError(f"unsupported metric: {metric}")


def clustered_bootstrap_ci(
    full_rows,
    ablated_rows,
    metric,
    samples=10000,
    seed=42,
    batch_size=250,
):
    if samples < 100:
        raise ValueError("bootstrap samples must be at least 100")
    rng = np.random.default_rng(seed)
    n_clusters = len(full_rows)
    values = np.empty(samples, dtype=np.float64)
    cursor = 0
    while cursor < samples:
        current = min(batch_size, samples - cursor)
        selected = rng.integers(0, n_clusters, size=(current, n_clusters))
        full_sum = full_rows[selected].sum(axis=1)
        ablated_sum = ablated_rows[selected].sum(axis=1)
        values[cursor : cursor + current] = (
            _metric_from_rows(full_sum, metric)
            - _metric_from_rows(ablated_sum, metric)
        )
        cursor += current
    low, high = np.quantile(values, (0.025, 0.975))
    return float(low), float(high)


def clustered_randomization_p(
    full_rows,
    ablated_rows,
    metric,
    samples=20000,
    seed=42,
    batch_size=1000,
):
    if samples < 100:
        raise ValueError("randomization samples must be at least 100")
    observed = abs(
        float(
            _metric_from_rows(full_rows.sum(axis=0), metric)
            - _metric_from_rows(ablated_rows.sum(axis=0), metric)
        )
    )
    rng = np.random.default_rng(seed)
    extreme = 0
    cursor = 0
    n_clusters = len(full_rows)
    while cursor < samples:
        current = min(batch_size, samples - cursor)
        swap = rng.integers(0, 2, size=(current, n_clusters), dtype=np.int8)
        swap = swap[..., None]
        left = ((1 - swap) * full_rows + swap * ablated_rows).sum(axis=1)
        right = (swap * full_rows + (1 - swap) * ablated_rows).sum(axis=1)
        null_difference = np.abs(
            _metric_from_rows(left, metric) - _metric_from_rows(right, metric)
        )
        extreme += int(np.sum(null_difference >= observed - 1e-15))
        cursor += current
    return (extreme + 1) / (samples + 1)


def matched_odds_ratio(full_only, ablated_only):
    correction = 0.5 if min(full_only, ablated_only) == 0 else 0.0
    left = float(full_only) + correction
    right = float(ablated_only) + correction
    estimate = left / right
    standard_error = math.sqrt(1.0 / left + 1.0 / right)
    return {
        "estimate": estimate,
        "ci95_low": math.exp(math.log(estimate) - 1.96 * standard_error),
        "ci95_high": math.exp(math.log(estimate) + 1.96 * standard_error),
        "continuity_correction": correction,
    }


def stable_seed(base_seed, mode, metric):
    digest = hashlib.sha256(f"{mode}|{metric}".encode("utf-8")).digest()
    offset = int.from_bytes(digest[:4], "big")
    return (int(base_seed) + offset) % (2**32)


def compare_one(full, ablated, cluster_ids, mode, args):
    check_matched(full, ablated)
    y_true = full["y_true"]
    full_metrics = binary_metrics(y_true, full["y_pred"], full["scores"])
    ablated_metrics = binary_metrics(
        y_true, ablated["y_pred"], ablated["scores"]
    )
    clusters_full, full_rows = cluster_counts(cluster_ids, y_true, full["y_pred"])
    clusters_ablated, ablated_rows = cluster_counts(
        cluster_ids, y_true, ablated["y_pred"]
    )
    if not np.array_equal(clusters_full, clusters_ablated):
        raise RuntimeError("cluster order differs unexpectedly")
    full_correct = full["y_pred"] == y_true
    ablated_correct = ablated["y_pred"] == y_true
    full_only = int(np.sum(full_correct & ~ablated_correct))
    ablated_only = int(np.sum(~full_correct & ablated_correct))
    result = {
        "mode": mode,
        "display_name": DISPLAY_NAMES.get(mode, mode),
        "full_prediction_path": full["path"],
        "ablation_prediction_path": ablated["path"],
        "n_pairs": int(len(y_true)),
        "n_conjecture_clusters": int(len(clusters_full)),
        "full_metrics": full_metrics,
        "ablation_metrics": ablated_metrics,
        "difference_full_minus_ablation": {
            key: (
                full_metrics[key] - ablated_metrics[key]
                if full_metrics.get(key) is not None
                and ablated_metrics.get(key) is not None
                else None
            )
            for key in ("acc", "f1", "recall", "precision", "auroc", "auprc")
        },
        "mcnemar": {
            "full_correct_ablation_wrong": full_only,
            "full_wrong_ablation_correct": ablated_only,
            "discordant": full_only + ablated_only,
            "exact_two_sided_p_raw": exact_mcnemar_p(full_only, ablated_only),
            "matched_odds_ratio": matched_odds_ratio(full_only, ablated_only),
        },
        "clustered": {},
    }
    for metric in ("acc", "f1"):
        seed = stable_seed(args.resampling_seed, mode, metric)
        ci_low, ci_high = clustered_bootstrap_ci(
            full_rows,
            ablated_rows,
            metric,
            samples=args.bootstrap_samples,
            seed=seed,
        )
        p_value = clustered_randomization_p(
            full_rows,
            ablated_rows,
            metric,
            samples=args.permutation_samples,
            seed=seed,
        )
        result["clustered"][metric] = {
            "difference": result["difference_full_minus_ablation"][metric],
            "paired_cluster_bootstrap_ci95": [ci_low, ci_high],
            "paired_cluster_randomization_two_sided_p_raw": p_value,
        }
    return result


def resolve_full_prediction(args, seed):
    if args.full_predictions:
        path = Path(args.full_predictions)
    elif args.full_results_root:
        path = Path(args.full_results_root) / f"seed_{seed}" / "test_predictions.json"
    else:
        path = (
            Path(args.ablation_root)
            / "full"
            / f"seed_{seed}"
            / "test_predictions.json"
        )
    if not path.is_file():
        raise FileNotFoundError(
            f"full-model predictions not found: {path}. Set --full-predictions "
            "or --full-results-root explicitly."
        )
    return path


def prediction_path(ablation_root, mode, seed):
    return Path(ablation_root) / mode / f"seed_{seed}" / "test_predictions.json"


def apply_multiple_testing(results, alpha):
    families = {
        "mcnemar": [item["mcnemar"]["exact_two_sided_p_raw"] for item in results],
        "cluster_acc": [
            item["clustered"]["acc"][
                "paired_cluster_randomization_two_sided_p_raw"
            ]
            for item in results
        ],
        "cluster_f1": [
            item["clustered"]["f1"][
                "paired_cluster_randomization_two_sided_p_raw"
            ]
            for item in results
        ],
    }
    adjusted = {name: holm_adjust(values) for name, values in families.items()}
    for index, item in enumerate(results):
        item["mcnemar"]["holm_adjusted_p"] = adjusted["mcnemar"][index]
        item["mcnemar"]["significant_after_holm"] = (
            adjusted["mcnemar"][index] < alpha
        )
        for metric, family in (("acc", "cluster_acc"), ("f1", "cluster_f1")):
            item["clustered"][metric]["holm_adjusted_p"] = adjusted[family][index]
            item["clustered"][metric]["significant_after_holm"] = (
                adjusted[family][index] < alpha
            )


def fmt_percent(value):
    return "--" if value is None else f"{100.0 * value:.2f}"


def fmt_p(value):
    return f"{value:.3g}" if value >= 0.001 else f"{value:.2e}"


def write_csv(payload, path):
    fields = (
        "variant",
        "full_acc_pct",
        "ablation_acc_pct",
        "delta_acc_pp",
        "delta_acc_ci95_low_pp",
        "delta_acc_ci95_high_pp",
        "cluster_acc_p_raw",
        "cluster_acc_p_holm",
        "full_f1_pct",
        "ablation_f1_pct",
        "delta_f1_pp",
        "delta_f1_ci95_low_pp",
        "delta_f1_ci95_high_pp",
        "cluster_f1_p_raw",
        "cluster_f1_p_holm",
        "mcnemar_p_raw",
        "mcnemar_p_holm",
        "matched_odds_ratio",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in payload["comparisons"]:
            acc = item["clustered"]["acc"]
            f1 = item["clustered"]["f1"]
            writer.writerow(
                {
                    "variant": item["display_name"],
                    "full_acc_pct": 100 * item["full_metrics"]["acc"],
                    "ablation_acc_pct": 100 * item["ablation_metrics"]["acc"],
                    "delta_acc_pp": 100 * acc["difference"],
                    "delta_acc_ci95_low_pp": 100 * acc["paired_cluster_bootstrap_ci95"][0],
                    "delta_acc_ci95_high_pp": 100 * acc["paired_cluster_bootstrap_ci95"][1],
                    "cluster_acc_p_raw": acc["paired_cluster_randomization_two_sided_p_raw"],
                    "cluster_acc_p_holm": acc["holm_adjusted_p"],
                    "full_f1_pct": 100 * item["full_metrics"]["f1"],
                    "ablation_f1_pct": 100 * item["ablation_metrics"]["f1"],
                    "delta_f1_pp": 100 * f1["difference"],
                    "delta_f1_ci95_low_pp": 100 * f1["paired_cluster_bootstrap_ci95"][0],
                    "delta_f1_ci95_high_pp": 100 * f1["paired_cluster_bootstrap_ci95"][1],
                    "cluster_f1_p_raw": f1["paired_cluster_randomization_two_sided_p_raw"],
                    "cluster_f1_p_holm": f1["holm_adjusted_p"],
                    "mcnemar_p_raw": item["mcnemar"]["exact_two_sided_p_raw"],
                    "mcnemar_p_holm": item["mcnemar"]["holm_adjusted_p"],
                    "matched_odds_ratio": item["mcnemar"]["matched_odds_ratio"]["estimate"],
                }
            )


def write_markdown(payload, path):
    lines = [
        "# MPTP2078 Seed-Conditional Ablation Significance",
        "",
        (
            f"Fixed training seed: `{payload['seed']}`. Resampling unit: conjecture "
            f"cluster (`n={payload['n_conjecture_clusters']}`); test pairs: "
            f"`n={payload['n_test_pairs']}`."
        ),
        "",
        "| Ablation | Delta ACC pp [95% CI] | Holm P (ACC) | Delta F1 pp [95% CI] | Holm P (F1) | Holm P (McNemar) | Matched OR |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in payload["comparisons"]:
        acc = item["clustered"]["acc"]
        f1 = item["clustered"]["f1"]
        odds = item["mcnemar"]["matched_odds_ratio"]["estimate"]
        lines.append(
            "| {name} | {acc:.2f} [{acc_l:.2f}, {acc_h:.2f}] | {acc_p} | "
            "{f1:.2f} [{f1_l:.2f}, {f1_h:.2f}] | {f1_p} | {mc_p} | {odds:.2f} |".format(
                name=item["display_name"],
                acc=100 * acc["difference"],
                acc_l=100 * acc["paired_cluster_bootstrap_ci95"][0],
                acc_h=100 * acc["paired_cluster_bootstrap_ci95"][1],
                acc_p=fmt_p(acc["holm_adjusted_p"]),
                f1=100 * f1["difference"],
                f1_l=100 * f1["paired_cluster_bootstrap_ci95"][0],
                f1_h=100 * f1["paired_cluster_bootstrap_ci95"][1],
                f1_p=fmt_p(f1["holm_adjusted_p"]),
                mc_p=fmt_p(item["mcnemar"]["holm_adjusted_p"]),
                odds=odds,
            )
        )
    lines.extend(
        [
            "",
            "Positive deltas favor Full LPWL. ACC is the pre-specified primary metric; F1 is secondary. Holm correction is applied across the available ablation comparisons separately for each test family.",
            "",
            "These paired tests quantify differences on the fixed seed and fixed test set. They do not establish robustness to retraining randomness. Use the priority three-seed run for mean +/- SD component results, and keep this conditional limitation in the caption.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def latex_escape(text):
    return text.replace("_", r"\_").replace("%", r"\%")


def write_latex(payload, path):
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Seed-conditional paired ablation tests on MPTP2078. Positive differences favor Full LPWL. Confidence intervals use conjecture-clustered paired bootstrap; $p_{\mathrm{H}}$ is the two-sided conjecture-cluster randomization $p$-value after Holm correction across ablations.}",
        r"\label{tab:ablation-significance}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Variant & $\Delta$ACC (pp) & $p_{\mathrm{H}}$ & $\Delta$F1 (pp) & $p_{\mathrm{H}}$ \\",
        r"\midrule",
    ]
    for item in payload["comparisons"]:
        acc = item["clustered"]["acc"]
        f1 = item["clustered"]["f1"]
        lines.append(
            "{} & {:.2f} [{:.2f}, {:.2f}] & {} & {:.2f} [{:.2f}, {:.2f}] & {} \\\\".format(
                latex_escape(item["display_name"]),
                100 * acc["difference"],
                100 * acc["paired_cluster_bootstrap_ci95"][0],
                100 * acc["paired_cluster_bootstrap_ci95"][1],
                fmt_p(acc["holm_adjusted_p"]),
                100 * f1["difference"],
                100 * f1["paired_cluster_bootstrap_ci95"][0],
                100 * f1["paired_cluster_bootstrap_ci95"][1],
                fmt_p(f1["holm_adjusted_p"]),
            )
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Conjecture-clustered paired tests for LPWL ablations."
    )
    parser.add_argument("--ablation-root", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--full-results-root", default="")
    parser.add_argument("--full-predictions", default="")
    parser.add_argument("--modes", default=" ".join(DEFAULT_MODES))
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--permutation-samples", type=int, default=20000)
    parser.add_argument("--resampling-seed", type=int, default=20270728)
    parser.add_argument("--alpha", type=float, default=0.05)
    return parser


def main():
    args = build_parser().parse_args()
    if not 0.0 < args.alpha < 1.0:
        raise ValueError("alpha must be between zero and one")
    modes = args.modes.replace(",", " ").split()
    if not modes or len(modes) != len(set(modes)):
        raise ValueError("modes must contain unique names")

    full_path = resolve_full_prediction(args, args.seed)
    full = load_prediction(full_path)
    test_path = resolve_test_path(Path(args.data_root))
    pairs = load_pairs(test_path)
    if len(pairs) != len(full["y_true"]):
        raise ValueError(
            f"test pair count {len(pairs)} differs from prediction count "
            f"{len(full['y_true'])}"
        )
    pair_labels = np.asarray([int(item[2]) for item in pairs], dtype=np.int64)
    if not np.array_equal(pair_labels, full["y_true"]):
        raise ValueError("test.json labels do not match saved prediction order")
    cluster_ids = [str(item[0]) for item in pairs]

    results = []
    missing = []
    for mode in modes:
        path = prediction_path(args.ablation_root, mode, args.seed)
        if not path.is_file():
            missing.append(str(path))
            continue
        results.append(
            compare_one(full, load_prediction(path), cluster_ids, mode, args)
        )
    if missing and not args.allow_missing:
        raise FileNotFoundError(
            "missing ablation prediction files:\n" + "\n".join(missing)
        )
    if not results:
        raise RuntimeError("no complete ablation prediction files were found")
    apply_multiple_testing(results, args.alpha)

    payload = {
        "schema_version": 1,
        "analysis": "fixed-seed paired ablation with conjecture-clustered resampling",
        "seed": args.seed,
        "test_path": str(test_path.resolve()),
        "test_split_sha256": full.get("split_hash"),
        "n_test_pairs": int(len(full["y_true"])),
        "n_conjecture_clusters": int(len(set(cluster_ids))),
        "alpha": args.alpha,
        "primary_metric": "ACC",
        "secondary_metric": "F1",
        "multiple_testing": "Holm correction across available ablations, separately per test family",
        "bootstrap_samples": args.bootstrap_samples,
        "permutation_samples": args.permutation_samples,
        "resampling_seed": args.resampling_seed,
        "missing_modes": missing,
        "comparisons": results,
        "claim_boundary": (
            "Inference is conditional on the saved training seed and fixed test set. "
            "Conjecture-clustered resampling accounts for repeated premise pairs within "
            "a conjecture, but not variability caused by retraining the neural model."
        ),
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "ablation_significance.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    write_csv(payload, output_dir / "ablation_significance.csv")
    write_markdown(payload, output_dir / "ablation_significance.md")
    write_latex(payload, output_dir / "ablation_significance.tex")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
