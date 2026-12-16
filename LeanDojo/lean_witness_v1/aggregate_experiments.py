import argparse
import csv
import json
import math
import os
import os.path as osp
from pathlib import Path

from .io import read_json, write_json


MAIN_METHODS = [
    ("Hybrid Retriever", None),
    ("Hybrid + Graph-only", "graph_only"),
    ("Hybrid + Tensorized Proof-Witness-R32", "tensor_r32"),
]

ABLATIONS = [
    ("Graph-only", "无跨图证明见证关系", "graph_only", "fused"),
    ("Explicit Proof-Witness", "显式枚举局部证明见证边", "explicit_witness", "fused"),
    ("Tensor Witness-R16", "检验较低张量秩", "tensor_r16", "fused"),
    ("Tensor Witness-R32 (Ours)", "完整张量化局部证明见证层", "tensor_r32", "fused"),
    ("- Relation Gate", "移除关系类型门控", "tensor_no_relation_gate", "fused"),
    ("- Hard Negatives", "改用原始随机负样本训练", "tensor_no_hard_negatives", "fused"),
    ("- Listwise Ranking Loss", "以 pairwise margin 替换 listwise loss", "tensor_no_listwise", "fused"),
    ("- Retrieval Score Fusion", "只使用神经模型分数重排", "tensor_r32", "raw"),
]


def mean_std(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return {"mean": None, "std": None, "count": 0}
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / max(1, len(values) - 1)
    return {
        "mean": mean,
        "std": math.sqrt(variance) if len(values) > 1 else 0.0,
        "count": len(values),
    }


def formatted(stat, *, percent=False, decimals=4):
    if not stat or stat["mean"] is None:
        return "TBD"
    scale = 100.0 if percent else 1.0
    mean = stat["mean"] * scale
    std = stat["std"] * scale
    shown_decimals = 2 if percent else decimals
    if stat["count"] > 1:
        return f"{mean:.{shown_decimals}f} +/- {std:.{shown_decimals}f}"
    return f"{mean:.{shown_decimals}f}"


def metric_files(results_root, split, variant, score_kind="fused"):
    base = Path(results_root, split, "retrieval", variant)
    suffix = "fused_metrics.json" if score_kind == "fused" else "raw_metrics.json"
    return sorted(base.glob(f"seed_*_{suffix}"))


def collect_retrieval_metrics(results_root, split, variant=None, score_kind="fused"):
    if variant is None:
        path = Path(results_root, split, "retrieval", "hybrid_metrics.json")
        paths = [path] if path.is_file() else []
    else:
        paths = metric_files(results_root, split, variant, score_kind)
    payloads = [read_json(str(path)) for path in paths]
    keys = (
        "candidate_recall@256",
        "recall@1",
        "recall@10",
        "recall@32",
        "mrr",
        "ndcg",
    )
    return {
        "metrics": {
            key: mean_std([payload.get("overall", {}).get(key) for payload in payloads])
            for key in keys
        },
        "seeds": len(payloads),
        "files": [str(path) for path in paths],
    }


def collect_efficiency(results_root, variant):
    paths = sorted(Path(results_root, "random", "models", variant).glob("seed_*/*_summary.json"))
    payloads = [read_json(str(path)) for path in paths]
    epoch_seconds = []
    for payload in payloads:
        epochs = payload.get("history", {}).get("train", [])
        if epochs:
            epoch_seconds.append(sum(float(row.get("seconds", 0.0)) for row in epochs) / len(epochs))
    return {
        "seconds_per_epoch": mean_std(epoch_seconds),
        "peak_gpu_memory_mb": mean_std([
            payload.get("peak_gpu_memory_mb") for payload in payloads
        ]),
        "parameter_count": mean_std([
            payload.get("trainable_parameter_count") for payload in payloads
        ]),
        "files": [str(path) for path in paths],
    }


def write_csv(path, rows):
    os.makedirs(osp.dirname(path), exist_ok=True)
    if not rows:
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path, title, rows):
    if not rows:
        content = f"# {title}\n\nNo completed results.\n"
    else:
        fields = list(rows[0])
        lines = [
            f"# {title}",
            "",
            "| " + " | ".join(fields) + " |",
            "|" + "|".join(["---"] * len(fields)) + "|",
        ]
        lines.extend(
            "| " + " | ".join(str(row[field]) for field in fields) + " |"
            for row in rows
        )
        content = "\n".join(lines) + "\n"
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(content)


def main():
    parser = argparse.ArgumentParser(description="Aggregate the two LeanDojo AAAI experiments.")
    parser.add_argument("--results_root", required=True)
    parser.add_argument("--output_dir", default="")
    args = parser.parse_args()
    output_dir = args.output_dir or osp.join(args.results_root, "tables")
    os.makedirs(output_dir, exist_ok=True)

    main_rows = []
    main_raw = []
    for split in ("random", "novel_premises"):
        for label, variant in MAIN_METHODS:
            collected = collect_retrieval_metrics(args.results_root, split, variant)
            metrics = collected["metrics"]
            main_rows.append({
                "方法": label,
                "Split": split,
                "Candidate R@256": formatted(metrics["candidate_recall@256"], percent=True),
                "R@1": formatted(metrics["recall@1"], percent=True),
                "R@10": formatted(metrics["recall@10"], percent=True),
                "R@32": formatted(metrics["recall@32"], percent=True),
                "MRR": formatted(metrics["mrr"]),
                "NDCG": formatted(metrics["ndcg"]),
                "Runs": collected["seeds"] or "TBD",
            })
            main_raw.append({"method": label, "split": split, **collected})

    full_r32 = collect_retrieval_metrics(args.results_root, "random", "tensor_r32")
    full_mrr = full_r32["metrics"]["mrr"]["mean"]
    ablation_rows = []
    ablation_raw = []
    for label, purpose, variant, score_kind in ABLATIONS:
        collected = collect_retrieval_metrics(
            args.results_root,
            "random",
            variant,
            score_kind=score_kind,
        )
        efficiency = collect_efficiency(args.results_root, variant)
        metrics = collected["metrics"]
        mrr = metrics["mrr"]["mean"]
        delta = "TBD"
        if label == "Tensor Witness-R32 (Ours)":
            delta = "-"
        elif mrr is not None and full_mrr is not None:
            delta = f"{mrr - full_mrr:+.4f}"
        ablation_rows.append({
            "变体": label,
            "验证目的": purpose,
            "R@1": formatted(metrics["recall@1"], percent=True),
            "R@10": formatted(metrics["recall@10"], percent=True),
            "MRR": formatted(metrics["mrr"]),
            "Delta MRR vs R32": delta,
            "Seconds/Epoch": formatted(efficiency["seconds_per_epoch"], decimals=1),
            "Peak GPU MB": formatted(efficiency["peak_gpu_memory_mb"], decimals=1),
            "Runs": collected["seeds"] or "TBD",
        })
        ablation_raw.append({
            "variant": label,
            "purpose": purpose,
            "score_kind": score_kind,
            "retrieval": collected,
            "efficiency": efficiency,
        })

    main_csv = osp.join(output_dir, "premise_retrieval_results.csv")
    ablation_csv = osp.join(output_dir, "ablation_efficiency_results.csv")
    main_md = osp.join(output_dir, "premise_retrieval_results.md")
    ablation_md = osp.join(output_dir, "ablation_efficiency_results.md")
    write_csv(main_csv, main_rows)
    write_csv(ablation_csv, ablation_rows)
    write_markdown(main_md, "Premise Retrieval 主实验", main_rows)
    write_markdown(ablation_md, "消融与效率实验", ablation_rows)
    write_json(main_raw, osp.join(output_dir, "premise_retrieval_results.json"))
    write_json(ablation_raw, osp.join(output_dir, "ablation_efficiency_results.json"))

    with open(osp.join(output_dir, "AAAI_TABLES.md"), "w", encoding="utf-8") as handle:
        handle.write(Path(main_md).read_text(encoding="utf-8"))
        handle.write("\n")
        handle.write(Path(ablation_md).read_text(encoding="utf-8"))
        handle.write(
            "\n说明：所有主结果均从 accessible premises 开始，测试候选池不注入正例；"
            "融合权重只在验证集选择。Delta MRR 以完整 R32 为参照。\n"
        )
    print(f"[aggregate] wrote two AAAI tables under {output_dir}")


if __name__ == "__main__":
    main()
