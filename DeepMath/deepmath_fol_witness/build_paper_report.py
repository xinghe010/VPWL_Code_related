import argparse
import json
import os
import os.path as osp


def _load_if_exists(path):
    if not osp.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _fmt(value):
    return "-" if value is None else f"{100 * value:.2f}"


def main():
    parser = argparse.ArgumentParser(
        description="Consolidate DeepMath AAAI artifacts into JSON and Markdown."
    )
    parser.add_argument("--results_root", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--output_md", required=True)
    parser.add_argument("--variants", nargs="+", required=True)
    args = parser.parse_args()

    rows = []
    for variant in args.variants:
        root = osp.join(args.results_root, variant)
        aggregate = _load_if_exists(osp.join(root, "aggregate.json"))
        ranking = _load_if_exists(osp.join(root, "retrieval_ranking_metrics.json"))
        if ranking is None:
            ranking = _load_if_exists(
                osp.join(root, "ensemble_ranking_metrics.json")
            )
        eprover = _load_if_exists(osp.join(root, "eprover", "cascade_metrics.json"))
        row = {"variant": variant}
        if aggregate:
            row["seed_aggregate"] = aggregate["metrics"]
        if ranking:
            row["ensemble_ranking"] = ranking["ranking"]
            row["ensemble_ranking_ci95"] = ranking.get(
                "ranking_group_bootstrap95", {}
            )
        if eprover:
            row["eprover"] = eprover
        rows.append(row)

    comparisons_dir = osp.join(args.results_root, "comparisons")
    comparisons = {}
    if osp.isdir(comparisons_dir):
        for name in sorted(os.listdir(comparisons_dir)):
            if name.endswith(".json"):
                comparisons[name] = _load_if_exists(
                    osp.join(comparisons_dir, name)
                )
    output = {"methods": rows, "comparisons": comparisons}
    os.makedirs(osp.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)

    lines = [
        "# DeepMath AAAI Experiment Report",
        "",
        "All neural values are mean over random seeds where aggregate files exist. "
        "E Prover values use the identical test theorem set, Top-K values, strategy, "
        "and timeout.",
        "",
        "## Premise Selection",
        "",
        "| Method | ACC | F1 | MRR | NDCG | R@32 | R@128 | R@1024 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        aggregate = row.get("seed_aggregate", {})
        ranking = row.get("ensemble_ranking", {})
        lines.append(
            "| {name} | {acc} | {f1} | {mrr} | {ndcg} | {r32} | {r128} | {r1024} |".format(
                name=row["variant"],
                acc=_fmt(aggregate.get("acc", {}).get("mean")),
                f1=_fmt(aggregate.get("f1", {}).get("mean")),
                mrr=_fmt(ranking.get("mrr")),
                ndcg=_fmt(ranking.get("ndcg")),
                r32=_fmt(ranking.get("recall@32")),
                r128=_fmt(ranking.get("recall@128")),
                r1024=_fmt(ranking.get("recall@1024")),
            )
        )
    lines.extend([
        "",
        "## E Prover",
        "",
        "| Method | Union solved | Union rate | Top-32 | Top-128 | Top-1024 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for row in rows:
        eprover = row.get("eprover")
        if not eprover:
            continue
        per_k = eprover.get("per_k", {})
        lines.append(
            "| {name} | {solved} | {rate} | {k32} | {k128} | {k1024} |".format(
                name=row["variant"],
                solved=eprover["proved_count"],
                rate=_fmt(eprover["proved_rate"]),
                k32=per_k.get("32", {}).get("solved_count", "-"),
                k128=per_k.get("128", {}).get("solved_count", "-"),
                k1024=per_k.get("1024", {}).get("solved_count", "-"),
            )
        )
    os.makedirs(osp.dirname(args.output_md), exist_ok=True)
    with open(args.output_md, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    print(f"[report] json={args.output_json} markdown={args.output_md}")


if __name__ == "__main__":
    main()
