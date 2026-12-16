import argparse
import csv
import json
from pathlib import Path

from .common import atomic_write_json, load_json_or_jsonl, parse_k_values, wilson_interval


def _round_solved(results, k):
    return {
        problem
        for problem, payload in results.items()
        if payload.get("k_results", {}).get(str(k), {}).get("proved", False)
    }


def _write_csv(path, fieldnames, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize_rounds(
    *, work_dir, test_problems, k_values, expected_rounds=10, output_dir=None,
    problem_limit=None
):
    work_dir = Path(work_dir)
    output_dir = Path(output_dir) if output_dir else work_dir / "summary"
    output_dir.mkdir(parents=True, exist_ok=True)
    k_values = parse_k_values(k_values)
    problems = load_json_or_jsonl(test_problems)
    if isinstance(problems, dict):
        problems = list(problems)
    if problem_limit is not None:
        problems = problems[:problem_limit]
    total = len(problems)

    rounds = {}
    for round_index in range(1, expected_rounds + 1):
        path = (
            work_dir
            / f"round_{round_index:02d}"
            / "fixed_k"
            / "evaluation_results.json"
        )
        if not path.is_file():
            continue
        results = json.loads(path.read_text(encoding="utf-8"))
        rounds[round_index] = {
            "path": str(path.resolve()),
            "solved": {k: _round_solved(results, k) for k in k_values},
        }

    by_k = {}
    for k in k_values:
        counts = {
            round_index: len(payload["solved"][k])
            for round_index, payload in rounds.items()
        }
        if counts:
            best_round = min(
                round_index
                for round_index, count in counts.items()
                if count == max(counts.values())
            )
            best_count = counts[best_round]
        else:
            best_round = None
            best_count = 0
        cumulative = set()
        for payload in rounds.values():
            cumulative.update(payload["solved"][k])
        low, high = wilson_interval(len(cumulative), total)
        by_k[str(k)] = {
            "round_1_count": counts.get(1),
            "best_single_count": best_count,
            "best_single_round": best_round,
            "cumulative_union_count": len(cumulative),
            "cumulative_union_rate": len(cumulative) / total if total else 0.0,
            "cumulative_union_wilson95_low": low,
            "cumulative_union_wilson95_high": high,
            "cumulative_union_problems": sorted(cumulative),
            "per_round_count": {str(key): value for key, value in sorted(counts.items())},
        }

    round_unions = {}
    for round_index, payload in rounds.items():
        solved = set()
        for k in k_values:
            solved.update(payload["solved"][k])
        round_unions[str(round_index)] = {
            "count": len(solved),
            "problems": sorted(solved),
        }
    all_round_all_k = set()
    for payload in round_unions.values():
        all_round_all_k.update(payload["problems"])

    summary = {
        "schema_version": 1,
        "status": "complete" if len(rounds) == expected_rounds else "partial",
        "metric_definition": {
            "single_round": "independent E Prover run at the stated fixed K",
            "best_single": "maximum solved count over completed rounds; ties use earliest round",
            "cumulative": "set union of solved theorem IDs, never the sum of round counts",
        },
        "expected_rounds": expected_rounds,
        "completed_rounds": sorted(rounds),
        "total_problems": total,
        "k_values": list(k_values),
        "by_k": by_k,
        "round_union_across_k": round_unions,
        "all_round_all_k_union_count": len(all_round_all_k),
        "all_round_all_k_union_problems": sorted(all_round_all_k),
    }
    atomic_write_json(summary, output_dir / "final_summary.json")

    paper_rows = []
    for k in k_values:
        item = by_k[str(k)]
        paper_rows.append(
            {
                "top_k": k,
                "round_1_solved": item["round_1_count"],
                "best_single_solved": item["best_single_count"],
                "best_single_round": item["best_single_round"],
                "ten_round_union_solved": item["cumulative_union_count"],
                "total": total,
                "ten_round_union_rate": f"{item['cumulative_union_rate']:.6f}",
                "union_wilson95_low": f"{item['cumulative_union_wilson95_low']:.6f}",
                "union_wilson95_high": f"{item['cumulative_union_wilson95_high']:.6f}",
            }
        )
    _write_csv(
        output_dir / "paper_table.csv",
        list(paper_rows[0]) if paper_rows else [],
        paper_rows,
    )

    per_round_rows = []
    for round_index, payload in sorted(rounds.items()):
        row = {"round": round_index}
        for k in k_values:
            row[f"top_{k}"] = len(payload["solved"][k])
        row["union_across_k"] = round_unions[str(round_index)]["count"]
        per_round_rows.append(row)
    fields = ["round", *[f"top_{k}" for k in k_values], "union_across_k"]
    _write_csv(output_dir / "per_round_counts.csv", fields, per_round_rows)

    lines = [
        "# MPTP2078 E Prover Results",
        "",
        "Each Top-K column is evaluated independently with the same E Prover protocol.",
        "The ten-round value is the union of theorem IDs solved across rounds, not a sum.",
        "",
        "| Top-K | Round 1 | Best single round | Best round | 10-round union |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in paper_rows:
        lines.append(
            f"| {row['top_k']} | {row['round_1_solved']}/{total} | "
            f"{row['best_single_solved']}/{total} | {row['best_single_round']} | "
            f"{row['ten_round_union_solved']}/{total} |"
        )
    lines.extend(
        [
            "",
            f"Completed rounds: {len(rounds)}/{expected_rounds}.",
            f"All-round/all-K union: {len(all_round_all_k)}/{total}.",
            "",
            "Best-single-round values are descriptive post-hoc maxima. Round 1 is the "
            "validation-selected binary checkpoint and should be reported separately.",
        ]
    )
    (output_dir / "paper_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"[summary] rounds={len(rounds)}/{expected_rounds} "
        f"all-round/all-K union={len(all_round_all_k)}/{total}",
        flush=True,
    )
    return summary


def build_parser():
    parser = argparse.ArgumentParser(description="Summarize fixed-K feedback rounds.")
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--test-problems", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--expected-rounds", type=int, default=10)
    parser.add_argument("--problem-limit", type=int, default=None)
    parser.add_argument(
        "--k-values", nargs="+", type=int, default=[64, 128, 256, 512, 1024]
    )
    return parser


def main():
    args = build_parser().parse_args()
    summarize_rounds(
        work_dir=args.work_dir,
        test_problems=args.test_problems,
        k_values=args.k_values,
        expected_rounds=args.expected_rounds,
        output_dir=args.output_dir,
        problem_limit=args.problem_limit,
    )


if __name__ == "__main__":
    main()
