import csv
import json
import math
from pathlib import Path


def save_json(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)


def _write_csv(path, fieldnames, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _pct(value):
    return f"{100.0 * value:.4f}"


def _number(value, digits=4):
    if value is None:
        return "N/A"
    if isinstance(value, float) and not math.isfinite(value):
        return "N/A"
    return f"{value:.{digits}f}"


def _scientific(value):
    if value is None:
        return "N/A"
    return f"{value:.3e}"


def _tex_escape(value):
    return str(value).replace("_", "\\_")


def _equivalence_rows(result):
    exactness = result["exactness"]
    gradient_error = exactness["deterministic_certificate"][
        "max_gradient_abs_error"
    ]
    rows = []
    for backend, label in (
        ("explicit", "Explicit materialization (w/o Join-Tensor)"),
        ("exact_join", "Exact Join-Tensor"),
    ):
        metrics = result["test_backends"][backend]["metrics"]
        is_reference = backend == "explicit"
        rows.append(
            {
                "backend": label,
                "accuracy_percent": _pct(metrics["acc"]),
                "f1_percent": _pct(metrics["f1"]),
                "auroc_percent": _pct(metrics["auroc"]),
                "prediction_disagreements": (
                    0
                    if is_reference
                    else exactness["prediction_disagreements"]
                ),
                "max_logit_abs_error": (
                    "0.000e+00"
                    if is_reference
                    else _scientific(exactness["max_test_logit_abs_error"])
                ),
                "max_graph_representation_abs_error": (
                    "0.000e+00"
                    if is_reference
                    else _scientific(
                        exactness["max_test_graph_representation_abs_error"]
                    )
                ),
                "max_gradient_abs_error": (
                    "0.000e+00"
                    if is_reference
                    else _scientific(gradient_error)
                ),
            }
        )
    return rows


def _efficiency_rows(result):
    efficiency = result["efficiency"]
    explicit = efficiency["backends"]["explicit"]
    exact = efficiency["backends"]["exact_join"]
    rows = []
    for backend, label, values in (
        ("explicit", "Explicit materialization (w/o Join-Tensor)", explicit),
        ("exact_join", "Exact Join-Tensor", exact),
    ):
        is_reference = backend == "explicit"
        rows.append(
            {
                "backend": label,
                "relation_payload_mib": _number(
                    values["relation_payload_bytes"] / (1024.0 ** 2), 3
                ),
                "inference_ms_per_batch": _number(
                    values["inference_ms_per_batch"], 3
                ),
                "forward_backward_ms_per_batch": _number(
                    values["forward_backward_ms_per_batch"], 3
                ),
                "inference_examples_per_second": _number(
                    values["inference_examples_per_second"], 2
                ),
                "peak_gpu_memory_mib": _number(
                    values["peak_gpu_memory_bytes"] / (1024.0 ** 2)
                    if values["peak_gpu_memory_bytes"] is not None
                    else None,
                    2,
                ),
                "payload_reduction_percent": (
                    "0.000"
                    if is_reference
                    else _number(efficiency["payload_reduction_fraction"] * 100.0, 3)
                ),
                "inference_speedup": (
                    "1.000"
                    if is_reference
                    else _number(efficiency["inference_speedup"], 3)
                ),
                "forward_backward_speedup": (
                    "1.000"
                    if is_reference
                    else _number(efficiency["forward_backward_speedup"], 3)
                ),
            }
        )
    return rows


def _relation_rows(result):
    rows = []
    for split, split_values in result["compression"]["splits"].items():
        for relation_name, values in split_values["relation_names"].items():
            rows.append(
                {
                    "split": split,
                    "relation": relation_name,
                    "explicit_edges": values["edges"],
                    "slots": values["slots"],
                    "memberships": values["memberships"],
                    "edges_per_slot": _number(
                        values["edges"] / max(1, values["slots"]), 3
                    ),
                    "edges_per_membership": _number(
                        values["edges"] / max(1, values["memberships"]), 3
                    ),
                }
            )
    return rows


def _markdown(result, equivalence_rows, efficiency_rows, relation_rows):
    exactness = result["exactness"]
    certificate = exactness["deterministic_certificate"]
    status = "PASS" if result["publication_readiness"]["passed"] else "FAIL"
    lines = [
        "# MPTP2078 Exact Join-Tensor Ablation",
        "",
        (
            "This appendix experiment uses one validation-selected seed-42 "
            "checkpoint. The two rows below share all learned parameters; only "
            "the execution backend changes. It is an implementation-equivalence "
            "and efficiency ablation, not a multi-seed superiority claim."
        ),
        "",
        "## Predictive Equivalence",
        "",
        "| Backend | ACC (%) | F1 (%) | AUROC (%) | Prediction disagreements | Max graph-vector error | Max logit error | Max gradient error |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in equivalence_rows:
        lines.append(
            "| {backend} | {accuracy_percent} | {f1_percent} | "
            "{auroc_percent} | {prediction_disagreements} | "
            "{max_graph_representation_abs_error} | "
            "{max_logit_abs_error} | {max_gradient_abs_error} |".format(**row)
        )
    lines.extend(
        [
            "",
            (
                f"Certificate status: **{status}** at tolerance "
                f"`{exactness['tolerance']:.1e}`. The deterministic check used "
                f"{certificate['batches']} batch(es) on "
                f"`{certificate['device']}`."
            ),
            "",
            "## Efficiency",
            "",
            "| Backend | Relation payload (MiB) | Inference (ms/batch) | Forward+backward (ms/batch) | Examples/s | Peak GPU (MiB) | Payload reduction (%) | Inference speedup | F+B speedup |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in efficiency_rows:
        lines.append(
            "| {backend} | {relation_payload_mib} | "
            "{inference_ms_per_batch} | {forward_backward_ms_per_batch} | "
            "{inference_examples_per_second} | {peak_gpu_memory_mib} | "
            "{payload_reduction_percent} | {inference_speedup}x | "
            "{forward_backward_speedup}x |".format(**row)
        )
    lines.extend(
        [
            "",
            (
                "Timing is model-compute-only and excludes DataLoader and "
                "host-to-device transfer. Relation payload counts only the "
                "similarity-relation representation; shared node tensors, "
                "strict proof-witness edges, parameters, and optimizer state "
                "are excluded."
            ),
            "",
            "## Relation Factorization",
            "",
            "| Split | Relation | Explicit edges | Slots | Memberships | Edges/slot | Edges/membership |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in relation_rows:
        lines.append(
            "| {split} | {relation} | {explicit_edges} | {slots} | "
            "{memberships} | {edges_per_slot} | "
            "{edges_per_membership} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Reporting Boundary",
            "",
            (
                "The exactness claim applies to the similarity-message operator "
                "defined in this experiment: explicit sparse aggregation and "
                "Join-Tensor contraction compute the same weighted relation-wise "
                "mean. Unifiable and complementary-literal relations remain "
                "explicit nonlinear residual edges. This result must not be "
                "used to relabel a historical LPWL checkpoint as a Join-Tensor "
                "checkpoint."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _latex(result, equivalence_rows, efficiency_rows):
    exactness = result["exactness"]
    seed = result["experiment"]["seed"]
    status = "passed" if result["publication_readiness"]["passed"] else "failed"
    lines = [
        "% Auto-generated by join_tensor_ablation.experiment.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        "\\caption{Exact Join-Tensor execution ablation on MPTP2078. Both backends use the same validation-selected checkpoint (seed "
        + str(seed)
        + ") and identical learned parameters.}",
        "\\label{tab:join_tensor_exactness}",
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        "Backend & ACC (\\%) & F1 (\\%) & AUROC (\\%) & Disagree. & $\\max|\\Delta h_G|$ & $\\max|\\Delta z|$ & $\\max|\\Delta g|$ \\\\",
        "\\midrule",
    ]
    for row in equivalence_rows:
        lines.append(
            f"{_tex_escape(row['backend'])} & {row['accuracy_percent']} & "
            f"{row['f1_percent']} & {row['auroc_percent']} & "
            f"{row['prediction_disagreements']} & "
            f"{row['max_graph_representation_abs_error']} & "
            f"{row['max_logit_abs_error']} & "
            f"{row['max_gradient_abs_error']} \\\\" 
        )
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\vspace{2pt}",
            "\\begin{minipage}{0.98\\linewidth}\\footnotesize",
            (
                "The deterministic forward/backward certificate "
                f"{status} at tolerance ${exactness['tolerance']:.1e}$. "
                "This is a backend-equivalence test rather than a stochastic "
                "model-comparison claim."
            ),
            "\\end{minipage}",
            "\\end{table*}",
            "",
            "\\begin{table*}[t]",
            "\\centering",
            "\\scriptsize",
            "\\caption{Join-Tensor payload and model-compute efficiency on MPTP2078.}",
            "\\label{tab:join_tensor_efficiency}",
            "\\begin{tabular}{lrrrrrrrr}",
            "\\toprule",
            "Backend & Payload (MiB) & Infer. (ms) & F+B (ms) & Ex./s & Peak GPU (MiB) & Reduction (\\%) & Infer. speedup & F+B speedup \\\\",
            "\\midrule",
        ]
    )
    for row in efficiency_rows:
        lines.append(
            f"{_tex_escape(row['backend'])} & {row['relation_payload_mib']} & "
            f"{row['inference_ms_per_batch']} & "
            f"{row['forward_backward_ms_per_batch']} & "
            f"{row['inference_examples_per_second']} & "
            f"{row['peak_gpu_memory_mib']} & "
            f"{row['payload_reduction_percent']} & "
            f"{row['inference_speedup']}x & "
            f"{row['forward_backward_speedup']}x \\\\"
        )
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\vspace{2pt}",
            "\\begin{minipage}{0.98\\linewidth}\\footnotesize",
            (
                "Timing excludes data loading and host-to-device transfer. "
                "Payload includes only similarity-relation indices, relation "
                "identifiers, weights, slots, and memberships."
            ),
            "\\end{minipage}",
            "\\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def write_reports(result, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    equivalence_rows = _equivalence_rows(result)
    efficiency_rows = _efficiency_rows(result)
    relation_rows = _relation_rows(result)

    save_json(result, output_dir / "tensor_ablation_results.json")
    _write_csv(
        output_dir / "appendix_exactness.csv",
        list(equivalence_rows[0]),
        equivalence_rows,
    )
    _write_csv(
        output_dir / "appendix_efficiency.csv",
        list(efficiency_rows[0]),
        efficiency_rows,
    )
    _write_csv(
        output_dir / "appendix_relation_compression.csv",
        list(relation_rows[0]),
        relation_rows,
    )
    (output_dir / "appendix_tensor_ablation.md").write_text(
        _markdown(result, equivalence_rows, efficiency_rows, relation_rows),
        encoding="utf-8",
    )
    (output_dir / "appendix_tensor_ablation.tex").write_text(
        _latex(result, equivalence_rows, efficiency_rows),
        encoding="utf-8",
    )
    return {
        "json": str(output_dir / "tensor_ablation_results.json"),
        "exactness_csv": str(output_dir / "appendix_exactness.csv"),
        "efficiency_csv": str(output_dir / "appendix_efficiency.csv"),
        "relation_csv": str(output_dir / "appendix_relation_compression.csv"),
        "markdown": str(output_dir / "appendix_tensor_ablation.md"),
        "latex": str(output_dir / "appendix_tensor_ablation.tex"),
    }
