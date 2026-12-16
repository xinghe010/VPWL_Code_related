import argparse
import csv
import json
from pathlib import Path

from .common import atomic_write_json, load_json_or_jsonl, parse_k_values, wilson_interval


def _write_csv(path, fieldnames, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _load_round(work_dir, round_index):
    results_path = (
        Path(work_dir)
        / f"round_{round_index:02d}"
        / "cascade"
        / "cascade_results.json"
    )
    if not results_path.is_file():
        return None
    results = json.loads(results_path.read_text(encoding="utf-8"))
    return {
        "path": str(results_path.resolve()),
        "results": results,
        "solved": {
            name: int(value["proved_k"])
            for name, value in results.items()
            if value.get("proved")
        },
    }


def _prefix_count(solved, k):
    return sum(proved_k <= k for proved_k in solved.values())


def summarize_cascade_rounds(
    *,
    work_dir,
    test_problems,
    k_values,
    expected_rounds=10,
    output_dir=None,
    problem_limit=None,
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

    zero_feedback = _load_round(work_dir, 0)
    rounds = {
        round_index: payload
        for round_index in range(1, expected_rounds + 1)
        for payload in [_load_round(work_dir, round_index)]
        if payload is not None
    }
    per_round = {}
    for round_index, payload in sorted(rounds.items()):
        per_round[str(round_index)] = {
            "proved_count": len(payload["solved"]),
            "cascade_prefix_counts": {
                str(k): _prefix_count(payload["solved"], k) for k in k_values
            },
            "solved_problems": sorted(payload["solved"]),
        }

    if rounds:
        best_single_count = max(len(payload["solved"]) for payload in rounds.values())
        best_single_round = min(
            index
            for index, payload in rounds.items()
            if len(payload["solved"]) == best_single_count
        )
    else:
        best_single_count = 0
        best_single_round = None

    by_k = {}
    for k in k_values:
        counts = {
            round_index: _prefix_count(payload["solved"], k)
            for round_index, payload in rounds.items()
        }
        best_count = max(counts.values()) if counts else 0
        best_round = min(
            (index for index, count in counts.items() if count == best_count),
            default=None,
        )
        union = {
            problem
            for payload in rounds.values()
            for problem, proved_k in payload["solved"].items()
            if proved_k <= k
        }
        low, high = wilson_interval(len(union), total)
        by_k[str(k)] = {
            "round_1_count": counts.get(1),
            "best_single_count": best_count,
            "best_single_round": best_round,
            "ten_round_union_count": len(union),
            "ten_round_union_rate": len(union) / total if total else 0.0,
            "ten_round_union_wilson95_low": low,
            "ten_round_union_wilson95_high": high,
            "ten_round_union_problems": sorted(union),
            "per_round_count": {str(key): value for key, value in sorted(counts.items())},
        }

    cumulative = {
        problem for payload in rounds.values() for problem in payload["solved"]
    }
    cumulative_low, cumulative_high = wilson_interval(len(cumulative), total)
    zero_payload = None
    if zero_feedback is not None:
        zero_payload = {
            "proved_count": len(zero_feedback["solved"]),
            "cascade_prefix_counts": {
                str(k): _prefix_count(zero_feedback["solved"], k) for k in k_values
            },
            "solved_problems": sorted(zero_feedback["solved"]),
            "claim": "validation-selected binary checkpoint before benchmark feedback",
        }

    summary = {
        "schema_version": 1,
        "status": "complete" if len(rounds) == expected_rounds else "partial",
        "protocol": "historical sequential first-success cascade",
        "claim_boundary": (
            "Round 0 is the no-feedback checkpoint. Rounds 1..N use proof feedback "
            "from this benchmark and are transductive. The ten-round union is not "
            "the success count of a single model."
        ),
        "metric_definition": {
            "cascade_prefix_at_k": "proved at the first successful stage K' <= K",
            "best_single": "maximum cascade prefix count over feedback rounds",
            "ten_round_union": "set union of theorem IDs over feedback rounds",
        },
        "expected_rounds": expected_rounds,
        "completed_rounds": sorted(rounds),
        "total_problems": total,
        "k_values": list(k_values),
        "zero_feedback_round": zero_payload,
        "per_round": per_round,
        "by_k": by_k,
        "best_single_round": best_single_round,
        "best_single_count": best_single_count,
        "best_single_rate": best_single_count / total if total else 0.0,
        "ten_round_cumulative_union_count": len(cumulative),
        "ten_round_cumulative_union_rate": len(cumulative) / total if total else 0.0,
        "ten_round_cumulative_union_wilson95_low": cumulative_low,
        "ten_round_cumulative_union_wilson95_high": cumulative_high,
        "ten_round_cumulative_union_problems": sorted(cumulative),
    }
    atomic_write_json(summary, output_dir / "final_summary.json")

    paper_rows = []
    for k in k_values:
        item = by_k[str(k)]
        paper_rows.append(
            {
                "cascade_top_k": k,
                "round_0_no_feedback": (
                    zero_payload["cascade_prefix_counts"][str(k)]
                    if zero_payload is not None
                    else None
                ),
                "round_1": item["round_1_count"],
                "best_single": item["best_single_count"],
                "best_round": item["best_single_round"],
                "ten_round_union": item["ten_round_union_count"],
                "total": total,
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
        row.update(
            {
                f"cascade_top_{k}": _prefix_count(payload["solved"], k)
                for k in k_values
            }
        )
        per_round_rows.append(row)
    _write_csv(
        output_dir / "per_round_counts.csv",
        ["round", *[f"cascade_top_{k}" for k in k_values]],
        per_round_rows,
    )

    lines = [
        "# MPTP2078 Historical Cascade Results",
        "",
        "A value at K means success by the first successful cascade stage at or below K.",
        "Rounds 1..10 are transductive proof-feedback rounds; Round 0 is feedback-free.",
        "",
        "| Cascade K | Round 0 | Round 1 | Best single | Best round | 10-round union |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in paper_rows:
        lines.append(
            f"| {row['cascade_top_k']} | {row['round_0_no_feedback']} | "
            f"{row['round_1']} | {row['best_single']} | {row['best_round']} | "
            f"{row['ten_round_union']} |"
        )
    lines.extend(
        [
            "",
            f"Completed feedback rounds: {len(rounds)}/{expected_rounds}.",
            f"Best single final-cascade round: {best_single_round} ({best_single_count}/{total}).",
            f"Ten-round cumulative union: {len(cumulative)}/{total}.",
            "",
            "Do not describe the ten-round union as one final model's success rate.",
        ]
    )
    (output_dir / "paper_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"[cascade summary] rounds={len(rounds)}/{expected_rounds} "
        f"best={best_single_count}/{total} cumulative={len(cumulative)}/{total}",
        flush=True,
    )
    return summary


def build_parser():
    parser = argparse.ArgumentParser(description="Summarize historical cascade rounds.")
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--test-problems", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--expected-rounds", type=int, default=10)
    parser.add_argument("--problem-limit", type=int, default=None)
    parser.add_argument(
        "--k-values", nargs="+", type=int, default=[32, 64, 128, 256, 512, 1024]
    )
    return parser


def main():
    args = build_parser().parse_args()
    summarize_cascade_rounds(
        work_dir=args.work_dir,
        test_problems=args.test_problems,
        k_values=args.k_values,
        expected_rounds=args.expected_rounds,
        output_dir=args.output_dir,
        problem_limit=args.problem_limit,
    )


if __name__ == "__main__":
    main()
