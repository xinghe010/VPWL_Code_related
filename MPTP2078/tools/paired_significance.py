"""Paired significance tests for two binary MPTP2078 result directories.

The default path is deliberately strict: both systems must have been run on
the same train/valid/test files and in the same test-example order.  Published
scalar numbers from another paper are not accepted because they do not provide
paired predictions.
"""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

from lpwl_v72.metrics import binary_metrics, mean_sd_t95


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def exact_mcnemar_p(left_only, right_only):
    left_only = int(left_only)
    right_only = int(right_only)
    discordant = left_only + right_only
    if discordant == 0:
        return 1.0
    tail = min(left_only, right_only)
    probability = sum(
        math.comb(discordant, value) for value in range(tail + 1)
    ) / (2 ** discordant)
    return min(1.0, 2.0 * probability)


def exact_sign_flip_p(differences):
    values = np.asarray(differences, dtype=np.float64).reshape(-1)
    if values.size < 2:
        raise ValueError("at least two paired seed differences are required")
    observed = abs(float(values.mean()))
    if values.size > 20:
        raise ValueError("exact enumeration is limited to at most 20 pairs")
    extreme = 0
    total = 1 << int(values.size)
    for mask in range(total):
        signs = np.asarray(
            [1.0 if mask & (1 << index) else -1.0 for index in range(values.size)]
        )
        if abs(float((signs * values).mean())) >= observed - 1e-15:
            extreme += 1
    return extreme / total


def holm_adjust(p_values):
    values = [float(value) for value in p_values]
    order = sorted(range(len(values)), key=lambda index: values[index])
    adjusted = [0.0] * len(values)
    running = 0.0
    total = len(values)
    for rank, index in enumerate(order):
        candidate = min(1.0, (total - rank) * values[index])
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted


def _f1(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    return 2.0 * precision * recall / max(1e-15, precision + recall)


def _metric_difference(y_true, ours, baseline, metric):
    if metric == "acc":
        return float(np.mean(ours == y_true) - np.mean(baseline == y_true))
    if metric == "f1":
        return _f1(y_true, ours) - _f1(y_true, baseline)
    raise ValueError(f"unsupported paired metric: {metric}")


def paired_bootstrap_ci(y_true, ours, baseline, metric, samples=10000, seed=42):
    y_true = np.asarray(y_true, dtype=np.int64)
    ours = np.asarray(ours, dtype=np.int64)
    baseline = np.asarray(baseline, dtype=np.int64)
    if not (len(y_true) == len(ours) == len(baseline)):
        raise ValueError("paired arrays must have equal length")
    if samples < 100:
        raise ValueError("bootstrap samples must be at least 100")
    rng = np.random.default_rng(seed)
    n = len(y_true)
    values = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        selected = rng.integers(0, n, size=n)
        values[index] = _metric_difference(
            y_true[selected], ours[selected], baseline[selected], metric
        )
    values.sort()
    low = float(values[int(0.025 * (samples - 1))])
    high = float(values[int(0.975 * (samples - 1))])
    return low, high


def paired_randomization_p(
    y_true, ours, baseline, metric, samples=10000, seed=42
):
    """Approximate paired permutation P value for a non-linear metric.

    Under the null of exchangeability, each example's two predictions may be
    swapped independently.  McNemar is reported separately for ACC; this test
    is mainly useful for F1.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    ours = np.asarray(ours, dtype=np.int64)
    baseline = np.asarray(baseline, dtype=np.int64)
    observed = abs(_metric_difference(y_true, ours, baseline, metric))
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(samples):
        swap = rng.integers(0, 2, size=len(y_true), dtype=np.int8).astype(bool)
        left = np.where(swap, baseline, ours)
        right = np.where(swap, ours, baseline)
        null_value = abs(_metric_difference(y_true, left, right, metric))
        if null_value >= observed - 1e-15:
            extreme += 1
    return (extreme + 1) / (samples + 1)


def _prediction_path(root, seed):
    return Path(root) / f"seed_{seed}" / "test_predictions.json"


def _load_bundle(root, seeds, allow_test_only_match=False):
    root = Path(root)
    records = []
    for seed in seeds:
        prediction_path = _prediction_path(root, seed)
        summary_path = prediction_path.parent / "summary.json"
        manifest_path = prediction_path.parent / "protocol_manifest.json"
        if not prediction_path.is_file():
            raise FileNotFoundError(prediction_path)
        if not summary_path.is_file() or not manifest_path.is_file():
            raise RuntimeError(
                f"{root}/seed_{seed} lacks summary/protocol manifest; "
                "strict significance requires both"
            )
        prediction = load_json(prediction_path)
        summary = load_json(summary_path)
        manifest = load_json(manifest_path)
        if summary.get("validation_only") is True or summary.get("test_evaluations") != 1:
            raise RuntimeError(f"{summary_path} is not a final test evaluation")
        y_true = np.asarray(prediction["y_true"], dtype=np.int64)
        y_pred = np.asarray(prediction["y_pred"], dtype=np.int64)
        scores = np.asarray(prediction["positive_score"], dtype=np.float64)
        sample_index = prediction.get("sample_index")
        if sample_index != list(range(len(y_true))):
            raise RuntimeError(f"{prediction_path} has non-canonical sample order")
        if not (len(y_true) == len(y_pred) == len(scores)):
            raise RuntimeError(f"prediction lengths differ in {prediction_path}")
        if not np.isin(y_true, (0, 1)).all() or not np.isin(y_pred, (0, 1)).all():
            raise RuntimeError(f"non-binary labels in {prediction_path}")
        if not np.isfinite(scores).all():
            raise RuntimeError(f"non-finite scores in {prediction_path}")
        if prediction.get("test_split_sha256") != manifest.get("sha256", {}).get("test"):
            raise RuntimeError(f"test hash mismatch inside {prediction_path}")
        records.append(
            {
                "seed": int(seed),
                "prediction": prediction,
                "summary": summary,
                "manifest": manifest,
                "y_true": y_true,
                "y_pred": y_pred,
                "scores": scores,
            }
        )

    reference = records[0]
    ref_hashes = reference["manifest"].get("sha256", {})
    ref_profile = reference["manifest"].get("profile")
    for record in records[1:]:
        hashes = record["manifest"].get("sha256", {})
        if hashes != ref_hashes or record["manifest"].get("profile") != ref_profile:
            raise RuntimeError(f"seeds in {root} use different data protocols")
        if not np.array_equal(record["y_true"], reference["y_true"]):
            raise RuntimeError(f"seeds in {root} use different test label order")
    if not allow_test_only_match and not ref_hashes.get("train"):
        raise RuntimeError("full protocol hashes are missing")
    return records


def _check_cross_protocol(ours, baseline, allow_test_only_match):
    ours_manifest = ours[0]["manifest"]
    baseline_manifest = baseline[0]["manifest"]
    ours_hashes = ours_manifest.get("sha256", {})
    baseline_hashes = baseline_manifest.get("sha256", {})
    required = ("test",) if allow_test_only_match else ("train", "valid", "test")
    mismatches = [
        name for name in required if ours_hashes.get(name) != baseline_hashes.get(name)
    ]
    if mismatches:
        raise RuntimeError(
            "paired comparison refused: split hashes differ for "
            + ", ".join(mismatches)
        )
    if ours_manifest.get("profile") != baseline_manifest.get("profile"):
        raise RuntimeError("paired comparison refused: protocol profiles differ")
    if not np.array_equal(ours[0]["y_true"], baseline[0]["y_true"]):
        raise RuntimeError(
            "paired comparison refused: test labels or sample order differ"
        )


def compare_prediction_roots(
    ours_root,
    baseline_root,
    seeds=(0, 1, 42, 123, 2025),
    bootstrap_samples=10000,
    permutation_samples=10000,
    seed=42,
    alpha=0.05,
    allow_test_only_match=False,
):
    seeds = [int(value) for value in seeds]
    if len(seeds) < 2 or len(seeds) != len(set(seeds)):
        raise ValueError("at least two unique seeds are required")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")
    ours = _load_bundle(ours_root, seeds, allow_test_only_match)
    baseline = _load_bundle(baseline_root, seeds, allow_test_only_match)
    _check_cross_protocol(ours, baseline, allow_test_only_match)
    y_true = ours[0]["y_true"]
    ours_scores = np.mean(np.stack([item["scores"] for item in ours]), axis=0)
    baseline_scores = np.mean(
        np.stack([item["scores"] for item in baseline]), axis=0
    )
    ours_pred = (ours_scores >= 0.5).astype(np.int64)
    baseline_pred = (baseline_scores >= 0.5).astype(np.int64)
    ours_metrics = binary_metrics(y_true, ours_pred, ours_scores)
    baseline_metrics = binary_metrics(y_true, baseline_pred, baseline_scores)
    ours_correct = ours_pred == y_true
    baseline_correct = baseline_pred == y_true
    ours_only = int(np.sum(ours_correct & ~baseline_correct))
    baseline_only = int(np.sum(~ours_correct & baseline_correct))

    per_seed = []
    for ours_item, baseline_item in zip(ours, baseline):
        ours_metric = binary_metrics(
            ours_item["y_true"], ours_item["y_pred"], ours_item["scores"]
        )
        baseline_metric = binary_metrics(
            baseline_item["y_true"], baseline_item["y_pred"], baseline_item["scores"]
        )
        ours_seed_correct = ours_item["y_pred"] == ours_item["y_true"]
        baseline_seed_correct = (
            baseline_item["y_pred"] == baseline_item["y_true"]
        )
        ours_seed_only = int(
            np.sum(ours_seed_correct & ~baseline_seed_correct)
        )
        baseline_seed_only = int(
            np.sum(~ours_seed_correct & baseline_seed_correct)
        )
        per_seed.append(
            {
                "seed": ours_item["seed"],
                "ours_acc": ours_metric["acc"],
                "baseline_acc": baseline_metric["acc"],
                "acc_difference": ours_metric["acc"] - baseline_metric["acc"],
                "ours_f1": ours_metric["f1"],
                "baseline_f1": baseline_metric["f1"],
                "f1_difference": ours_metric["f1"] - baseline_metric["f1"],
                "ours_correct_baseline_wrong": ours_seed_only,
                "baseline_correct_ours_wrong": baseline_seed_only,
                "mcnemar_exact_p": exact_mcnemar_p(
                    ours_seed_only, baseline_seed_only
                ),
            }
        )
    adjusted_seed_p = holm_adjust([item["mcnemar_exact_p"] for item in per_seed])
    for item, adjusted in zip(per_seed, adjusted_seed_p):
        item["mcnemar_holm_adjusted_p_across_seeds"] = adjusted
    acc_differences = [item["acc_difference"] for item in per_seed]
    f1_differences = [item["f1_difference"] for item in per_seed]
    acc_ci = mean_sd_t95(acc_differences)
    f1_ci = mean_sd_t95(f1_differences)
    acc_bootstrap = paired_bootstrap_ci(
        y_true, ours_pred, baseline_pred, "acc", bootstrap_samples, seed
    )
    f1_bootstrap = paired_bootstrap_ci(
        y_true, ours_pred, baseline_pred, "f1", bootstrap_samples, seed
    )
    mcnemar_p = exact_mcnemar_p(ours_only, baseline_only)
    f1_randomization_p = paired_randomization_p(
        y_true,
        ours_pred,
        baseline_pred,
        "f1",
        permutation_samples,
        seed,
    )
    acc_sign_flip_p = exact_sign_flip_p(acc_differences)
    f1_sign_flip_p = exact_sign_flip_p(f1_differences)
    payload = {
        "schema_version": 1,
        "ours_root": str(Path(ours_root).resolve()),
        "baseline_root": str(Path(baseline_root).resolve()),
        "seeds": seeds,
        "n_test": int(len(y_true)),
        "protocol_profile": ours[0]["manifest"].get("profile"),
        "strict_full_protocol_match": not allow_test_only_match,
        "significance_level_alpha": float(alpha),
        "ensemble": {
            "analysis_role": (
                "secondary score-averaged ensemble analysis; do not use this P "
                "value for a table whose primary result is mean over independent runs"
            ),
            "ours": ours_metrics,
            "baseline": baseline_metrics,
            "acc_difference": ours_metrics["acc"] - baseline_metrics["acc"],
            "f1_difference": ours_metrics["f1"] - baseline_metrics["f1"],
            "ours_correct_baseline_wrong": ours_only,
            "baseline_correct_ours_wrong": baseline_only,
            "discordant": ours_only + baseline_only,
            "exact_two_sided_mcnemar_p": mcnemar_p,
            "mcnemar_significant_at_alpha": mcnemar_p < alpha,
            "acc_paired_bootstrap95": {
                "low": acc_bootstrap[0],
                "high": acc_bootstrap[1],
            },
            "f1_paired_bootstrap95": {
                "low": f1_bootstrap[0],
                "high": f1_bootstrap[1],
            },
            "f1_paired_randomization_p": f1_randomization_p,
            "f1_randomization_significant_at_alpha": f1_randomization_p < alpha,
        },
        "seed_level": {
            "analysis_role": "primary repeated-training comparison",
            "acc_difference": acc_ci,
            "f1_difference": f1_ci,
            "acc_exact_sign_flip_p": acc_sign_flip_p,
            "f1_exact_sign_flip_p": f1_sign_flip_p,
            "acc_sign_flip_significant_at_alpha": acc_sign_flip_p < alpha,
            "f1_sign_flip_significant_at_alpha": f1_sign_flip_p < alpha,
            "per_seed": per_seed,
        },
        "resampling": {
            "bootstrap_samples": int(bootstrap_samples),
            "permutation_samples": int(permutation_samples),
            "seed": int(seed),
        },
        "claim_boundary": (
            "A P value against a published scalar ACC is not computed. The paired "
            "tests are valid only for predictions generated on the matched protocol. "
            "The ensemble tests apply only if the ensemble itself is reported. With "
            "five seeds, the smallest two-sided exact sign-flip P is 0.0625."
        ),
    }
    return payload


def _write_markdown(payload, path, ours_name, baseline_name):
    ensemble = payload["ensemble"]
    seed_level = payload["seed_level"]
    lines = [
        "# Paired MPTP2078 Significance Report",
        "",
        f"Ours: `{ours_name}`; baseline: `{baseline_name}`.",
        f"Full train/valid/test protocol match: `{payload['strict_full_protocol_match']}`.",
        f"Pre-specified significance level: alpha = {payload['significance_level_alpha']:.3f}.",
        "",
        "| Quantity | Value |",
        "|---|---:|",
        f"| Secondary ensemble ACC difference | {ensemble['acc_difference']:.6f} |",
        f"| Secondary ensemble F1 difference | {ensemble['f1_difference']:.6f} |",
        f"| Secondary ensemble McNemar P (ACC) | {ensemble['exact_two_sided_mcnemar_p']:.6g} |",
        f"| Secondary ensemble randomization P (F1) | {ensemble['f1_paired_randomization_p']:.6g} |",
        f"| ACC paired bootstrap 95% CI | [{ensemble['acc_paired_bootstrap95']['low']:.6f}, {ensemble['acc_paired_bootstrap95']['high']:.6f}] |",
        f"| F1 paired bootstrap 95% CI | [{ensemble['f1_paired_bootstrap95']['low']:.6f}, {ensemble['f1_paired_bootstrap95']['high']:.6f}] |",
        f"| Exact seed sign-flip P (ACC) | {seed_level['acc_exact_sign_flip_p']:.6g} |",
        f"| Exact seed sign-flip P (F1) | {seed_level['f1_exact_sign_flip_p']:.6g} |",
        "",
        "The seed-level intervals are descriptive uncertainty over independent runs; "
        "the exact seed sign-flip tests are the primary repeated-training tests. The "
        "sample-level ensemble tests are secondary and require reporting that ensemble.",
        "Do not apply these P values to an external paper's unpaired scalar result.",
        "",
    ]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Strict paired significance tests for MPTP binary predictions."
    )
    parser.add_argument("--ours-results", required=True)
    parser.add_argument("--baseline-results", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--ours-name", default="ours")
    parser.add_argument("--baseline-name", default="baseline")
    parser.add_argument("--seeds", default="0 1 42 123 2025")
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--permutation-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument(
        "--allow-test-only-match",
        action="store_true",
        help="exploratory only; do not treat as publication-grade full protocol match",
    )
    return parser


def main():
    args = build_parser().parse_args()
    seeds = [int(value) for value in args.seeds.replace(",", " ").split()]
    payload = compare_prediction_roots(
        args.ours_results,
        args.baseline_results,
        seeds=seeds,
        bootstrap_samples=args.bootstrap_samples,
        permutation_samples=args.permutation_samples,
        seed=args.seed,
        alpha=args.alpha,
        allow_test_only_match=args.allow_test_only_match,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _write_markdown(
        payload,
        output.with_suffix(".md"),
        args.ours_name,
        args.baseline_name,
    )
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
