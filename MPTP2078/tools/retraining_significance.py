"""Matched-seed statistics for LPWL repeated-training ablations."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


DISPLAY_NAMES = {
    "no_cross_attention": "w/o Cross-Attention",
    "no_edge_type": "w/o Edge-Type Encoding",
    "no_structured_alignment": "w/o Structured Alignment",
    "no_literal_pool": "w/o Literal-Witness Pooling",
    "proof_witness_only": "Proof-Witness Only",
    "similarity_only": "Similarity Only",
}

MATCHED_ARGS = (
    "protocol",
    "epochs",
    "batch_size",
    "hidden",
    "layers",
    "lr",
    "weight_decay",
    "lr_step",
    "lr_gamma",
    "dropout",
    "type_dim",
    "n_rules",
    "variable_policy",
)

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


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _beta_continued_fraction(a, b, x):
    maximum_iterations = 200
    epsilon = 3.0e-14
    floor = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = floor if abs(d) < floor else d
    d = 1.0 / d
    result = d
    for index in range(1, maximum_iterations + 1):
        twice = 2 * index
        aa = index * (b - index) * x / ((qam + twice) * (a + twice))
        d = 1.0 + aa * d
        d = floor if abs(d) < floor else d
        c = 1.0 + aa / c
        c = floor if abs(c) < floor else c
        d = 1.0 / d
        result *= d * c
        aa = -(a + index) * (qab + index) * x / (
            (a + twice) * (qap + twice)
        )
        d = 1.0 + aa * d
        d = floor if abs(d) < floor else d
        c = 1.0 + aa / c
        c = floor if abs(c) < floor else c
        d = 1.0 / d
        delta = d * c
        result *= delta
        if abs(delta - 1.0) < epsilon:
            return result
    raise RuntimeError("incomplete beta continued fraction did not converge")


def regularized_incomplete_beta(x, a, b):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_factor = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    factor = math.exp(log_factor)
    if x < (a + 1.0) / (a + b + 2.0):
        return factor * _beta_continued_fraction(a, b, x) / a
    return 1.0 - factor * _beta_continued_fraction(b, a, 1.0 - x) / b


def student_t_two_sided_p(t_value, df):
    if df < 1:
        raise ValueError("degrees of freedom must be positive")
    t_value = abs(float(t_value))
    if math.isinf(t_value):
        return 0.0
    x = df / (df + t_value * t_value)
    return regularized_incomplete_beta(x, 0.5 * df, 0.5)


def exact_sign_flip_p(differences):
    values = np.asarray(differences, dtype=np.float64)
    if len(values) < 2:
        raise ValueError("at least two matched seeds are required")
    observed = abs(float(values.mean()))
    extreme = 0
    total = 1 << len(values)
    for mask in range(total):
        signs = np.asarray(
            [1.0 if mask & (1 << index) else -1.0 for index in range(len(values))]
        )
        if abs(float(np.mean(values * signs))) >= observed - 1e-15:
            extreme += 1
    return extreme / total


def holm_adjust(values):
    order = sorted(range(len(values)), key=lambda index: values[index])
    adjusted = [0.0] * len(values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(values) - rank) * values[index]))
        adjusted[index] = running
    return adjusted


def summarize_paired(full_values, ablated_values):
    full_values = np.asarray(full_values, dtype=np.float64)
    ablated_values = np.asarray(ablated_values, dtype=np.float64)
    differences = full_values - ablated_values
    n = len(differences)
    if n < 2:
        raise ValueError("at least two matched seeds are required")
    mean_difference = float(differences.mean())
    sd_difference = float(differences.std(ddof=1))
    standard_error = sd_difference / math.sqrt(n)
    critical = T_CRITICAL_975[n - 1]
    if sd_difference == 0.0:
        t_statistic_for_p = math.inf if mean_difference != 0.0 else 0.0
        t_statistic = None
        effect_dz = None
    else:
        t_statistic = mean_difference / standard_error
        t_statistic_for_p = t_statistic
        effect_dz = mean_difference / sd_difference
    return {
        "n": n,
        "full_mean": float(full_values.mean()),
        "full_sample_sd": float(full_values.std(ddof=1)),
        "ablation_mean": float(ablated_values.mean()),
        "ablation_sample_sd": float(ablated_values.std(ddof=1)),
        "difference_mean": mean_difference,
        "difference_sample_sd": sd_difference,
        "difference_ci95_low": mean_difference - critical * standard_error,
        "difference_ci95_high": mean_difference + critical * standard_error,
        "paired_t_statistic": t_statistic,
        "paired_t_df": n - 1,
        "paired_t_two_sided_p_raw": student_t_two_sided_p(
            t_statistic_for_p, n - 1
        ),
        "cohen_dz": effect_dz,
        "zero_difference_variance": sd_difference == 0.0,
        "exact_sign_flip_two_sided_p": exact_sign_flip_p(differences),
        "per_seed_differences": differences.tolist(),
    }


def load_run(root, seed):
    run_dir = Path(root) / f"seed_{seed}"
    summary_path = run_dir / "summary.json"
    manifest_path = run_dir / "protocol_manifest.json"
    predictions_path = run_dir / "test_predictions.json"
    for path in (summary_path, manifest_path, predictions_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    summary = load_json(summary_path)
    manifest = load_json(manifest_path)
    predictions = load_json(predictions_path)
    if summary.get("validation_only") is True or summary.get("test_evaluations") != 1:
        raise RuntimeError(f"not a final one-time test evaluation: {summary_path}")
    if summary.get("final_test") is None:
        raise RuntimeError(f"final_test missing: {summary_path}")
    if predictions.get("test_split_sha256") != manifest.get("sha256", {}).get("test"):
        raise RuntimeError(f"test split hash mismatch: {predictions_path}")
    return {
        "summary": summary,
        "manifest": manifest,
        "predictions": predictions,
        "summary_path": str(summary_path.resolve()),
    }


def check_matched(full, ablated, mode, seed):
    full_manifest = full["manifest"]
    ablated_manifest = ablated["manifest"]
    if full_manifest.get("profile") != ablated_manifest.get("profile"):
        raise RuntimeError(f"protocol profile mismatch for {mode} seed {seed}")
    if full_manifest.get("sha256") != ablated_manifest.get("sha256"):
        raise RuntimeError(f"data hashes mismatch for {mode} seed {seed}")
    full_args = full["summary"].get("args", {})
    ablated_args = ablated["summary"].get("args", {})
    mismatches = [
        key for key in MATCHED_ARGS if full_args.get(key) != ablated_args.get(key)
    ]
    if mismatches:
        raise RuntimeError(
            f"training arguments differ for {mode} seed {seed}: {mismatches}"
        )
    if int(full_args.get("seed")) != seed or int(ablated_args.get("seed")) != seed:
        raise RuntimeError(f"saved seed differs from requested seed {seed}")
    if full_args.get("ablation", "full") != "full":
        raise RuntimeError(f"full run is not Full LPWL for seed {seed}")
    if ablated_args.get("ablation") != mode:
        raise RuntimeError(f"ablation label mismatch for {mode} seed {seed}")
    full_predictions = full["predictions"]
    ablated_predictions = ablated["predictions"]
    for field in ("sample_index", "y_true"):
        if full_predictions.get(field) != ablated_predictions.get(field):
            raise RuntimeError(f"prediction order differs for {mode} seed {seed}")


def fmt_p(value):
    return f"{value:.3g}" if value >= 0.001 else f"{value:.2e}"


def latex_escape(text):
    return text.replace("_", r"\_").replace("%", r"\%")


def write_outputs(payload, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "retraining_significance.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    fields = (
        "variant",
        "seeds",
        "delta_acc_pp",
        "delta_acc_ci95_low_pp",
        "delta_acc_ci95_high_pp",
        "paired_t_acc_p_raw",
        "paired_t_acc_p_holm",
        "acc_cohen_dz",
        "acc_exact_sign_flip_p",
        "delta_f1_pp",
        "delta_f1_ci95_low_pp",
        "delta_f1_ci95_high_pp",
        "paired_t_f1_p_raw",
        "paired_t_f1_p_holm",
        "f1_cohen_dz",
        "f1_exact_sign_flip_p",
    )
    with (output_dir / "retraining_significance.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in payload["comparisons"]:
            acc = item["metrics"]["acc"]
            f1 = item["metrics"]["f1"]
            writer.writerow(
                {
                    "variant": item["display_name"],
                    "seeds": " ".join(str(value) for value in item["seeds"]),
                    "delta_acc_pp": 100 * acc["difference_mean"],
                    "delta_acc_ci95_low_pp": 100 * acc["difference_ci95_low"],
                    "delta_acc_ci95_high_pp": 100 * acc["difference_ci95_high"],
                    "paired_t_acc_p_raw": acc["paired_t_two_sided_p_raw"],
                    "paired_t_acc_p_holm": acc["paired_t_holm_adjusted_p"],
                    "acc_cohen_dz": acc["cohen_dz"],
                    "acc_exact_sign_flip_p": acc["exact_sign_flip_two_sided_p"],
                    "delta_f1_pp": 100 * f1["difference_mean"],
                    "delta_f1_ci95_low_pp": 100 * f1["difference_ci95_low"],
                    "delta_f1_ci95_high_pp": 100 * f1["difference_ci95_high"],
                    "paired_t_f1_p_raw": f1["paired_t_two_sided_p_raw"],
                    "paired_t_f1_p_holm": f1["paired_t_holm_adjusted_p"],
                    "f1_cohen_dz": f1["cohen_dz"],
                    "f1_exact_sign_flip_p": f1["exact_sign_flip_two_sided_p"],
                }
            )
    markdown = [
        "# MPTP2078 Matched-Seed Ablation Statistics",
        "",
        "Positive deltas favor Full LPWL. Values are matched-seed mean differences with 95% Student t intervals.",
        "",
        "| Ablation | Seeds | Delta ACC pp [95% CI] | Holm P | Cohen dz | Delta F1 pp [95% CI] | Holm P | Cohen dz |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    latex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Matched-seed repeated-training analysis on MPTP2078. Positive differences favor Full LPWL. Intervals and paired $t$ tests are computed over matched random seeds; $p_{\mathrm{H}}$ denotes Holm adjustment across the listed ablations.}",
        r"\label{tab:ablation-retraining}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Variant & Seeds & $\Delta$ACC (pp) & $p_{\mathrm{H}}$ & $\Delta$F1 (pp) & $p_{\mathrm{H}}$ \\",
        r"\midrule",
    ]
    for item in payload["comparisons"]:
        acc = item["metrics"]["acc"]
        f1 = item["metrics"]["f1"]
        dz_acc = "--" if acc["cohen_dz"] is None else f"{acc['cohen_dz']:.2f}"
        dz_f1 = "--" if f1["cohen_dz"] is None else f"{f1['cohen_dz']:.2f}"
        markdown.append(
            "| {name} | {n} | {acc:.2f} [{acc_l:.2f}, {acc_h:.2f}] | {acc_p} | {acc_d} | "
            "{f1:.2f} [{f1_l:.2f}, {f1_h:.2f}] | {f1_p} | {f1_d} |".format(
                name=item["display_name"],
                n=len(item["seeds"]),
                acc=100 * acc["difference_mean"],
                acc_l=100 * acc["difference_ci95_low"],
                acc_h=100 * acc["difference_ci95_high"],
                acc_p=fmt_p(acc["paired_t_holm_adjusted_p"]),
                acc_d=dz_acc,
                f1=100 * f1["difference_mean"],
                f1_l=100 * f1["difference_ci95_low"],
                f1_h=100 * f1["difference_ci95_high"],
                f1_p=fmt_p(f1["paired_t_holm_adjusted_p"]),
                f1_d=dz_f1,
            )
        )
        latex.append(
            "{} & {} & {:.2f} [{:.2f}, {:.2f}] & {} & {:.2f} [{:.2f}, {:.2f}] & {} \\\\".format(
                latex_escape(item["display_name"]),
                len(item["seeds"]),
                100 * acc["difference_mean"],
                100 * acc["difference_ci95_low"],
                100 * acc["difference_ci95_high"],
                fmt_p(acc["paired_t_holm_adjusted_p"]),
                100 * f1["difference_mean"],
                100 * f1["difference_ci95_low"],
                100 * f1["difference_ci95_high"],
                fmt_p(f1["paired_t_holm_adjusted_p"]),
            )
        )
    markdown.extend(["", payload["claim_boundary"]])
    markdown.extend(
        [
            "",
            "Exact sign-flip sensitivity P values: "
            + "; ".join(
                "{name} ACC={acc}, F1={f1}".format(
                    name=item["display_name"],
                    acc=fmt_p(
                        item["metrics"]["acc"]["exact_sign_flip_two_sided_p"]
                    ),
                    f1=fmt_p(
                        item["metrics"]["f1"]["exact_sign_flip_two_sided_p"]
                    ),
                )
                for item in payload["comparisons"]
            ),
        ]
    )
    latex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (output_dir / "retraining_significance.md").write_text(
        "\n".join(markdown) + "\n", encoding="utf-8"
    )
    (output_dir / "retraining_significance.tex").write_text(
        "\n".join(latex) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Matched-seed repeated-training statistics for LPWL ablations."
    )
    parser.add_argument("--full-results-root", required=True)
    parser.add_argument("--ablation-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--modes", default="similarity_only")
    parser.add_argument("--seeds", default="0 1 42")
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()
    modes = args.modes.replace(",", " ").split()
    seeds = [int(value) for value in args.seeds.replace(",", " ").split()]
    if len(seeds) < 2 or len(seeds) != len(set(seeds)):
        raise ValueError("at least two unique matched seeds are required")
    if len(modes) == 0 or len(modes) != len(set(modes)):
        raise ValueError("modes must be non-empty and unique")
    if not 0.0 < args.alpha < 1.0:
        raise ValueError("alpha must be between zero and one")

    full_runs = {
        seed: load_run(Path(args.full_results_root), seed) for seed in seeds
    }
    comparisons = []
    for mode in modes:
        metrics = {"acc": [], "f1": []}
        full_metrics = {"acc": [], "f1": []}
        source_paths = []
        for seed in seeds:
            full = full_runs[seed]
            ablated = load_run(Path(args.ablation_root) / mode, seed)
            check_matched(full, ablated, mode, seed)
            source_paths.extend([full["summary_path"], ablated["summary_path"]])
            for metric in metrics:
                full_metrics[metric].append(full["summary"]["final_test"][metric])
                metrics[metric].append(ablated["summary"]["final_test"][metric])
        comparisons.append(
            {
                "mode": mode,
                "display_name": DISPLAY_NAMES.get(mode, mode),
                "seeds": seeds,
                "metrics": {
                    metric: summarize_paired(full_metrics[metric], metrics[metric])
                    for metric in metrics
                },
                "source_summaries": source_paths,
            }
        )

    for metric in ("acc", "f1"):
        adjusted = holm_adjust(
            [
                item["metrics"][metric]["paired_t_two_sided_p_raw"]
                for item in comparisons
            ]
        )
        for item, value in zip(comparisons, adjusted):
            item["metrics"][metric]["paired_t_holm_adjusted_p"] = value
            item["metrics"][metric]["significant_after_holm"] = value < args.alpha

    payload = {
        "schema_version": 1,
        "analysis": "matched-seed repeated-training ablation",
        "primary_metric": "ACC",
        "secondary_metric": "F1",
        "alpha": args.alpha,
        "multiple_testing": "Holm correction across listed ablations, separately for ACC and F1",
        "comparisons": comparisons,
        "claim_boundary": (
            f"Inference uses only {len(seeds)} matched training seeds. Paired t tests "
            "assume approximately normal seed-level differences and have low power at "
            "this sample size. Exact sign-flip P values are included as a conservative "
            "sensitivity analysis. These tests do not repair the conjecture overlap in "
            "the legacy pair-level train/test split."
        ),
    }
    write_outputs(payload, Path(args.output_dir))
    print(json.dumps(payload, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
