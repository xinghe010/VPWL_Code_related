import argparse
import concurrent.futures
import os
import os.path as osp
import subprocess
import time
from collections import Counter

from .io import load_statements, read_json, read_jsonl, write_json
from .statistics_utils import wilson_ci


SUCCESS_MARKERS = (
    "SZS status Theorem",
    "SZS status Unsatisfiable",
    "Proof found!",
)
STRATEGY_ORDER = ("satauto", "auto", "none")


def strategy_args(strategy):
    if strategy == "satauto":
        return ["--satauto-schedule"]
    if strategy == "auto":
        return ["--auto-schedule"]
    if strategy == "none":
        return []
    raise ValueError(f"unknown E prover strategy: {strategy}")


def classify_output(output, returncode=None, timeout=False):
    if timeout:
        return "timeout"
    if any(marker in output for marker in SUCCESS_MARKERS):
        return "solved"
    if "SZS status" in output:
        marker = output.split("SZS status", 1)[1].strip().split(None, 1)[0]
        return f"szs_{marker.lower()}"
    lower = output.lower()
    if "usage:" in lower or "unknown option" in lower or "invalid option" in lower:
        return "bad_eprover_option"
    if "syntax error" in lower or "parse error" in lower or "cannot parse" in lower:
        return "tptp_parse_error"
    if returncode not in (None, 0):
        return f"eprover_returncode_{returncode}"
    return "not_solved"


def build_cmd(problem_path, eprover_bin, timeout_sec, extra_args, strategy):
    cmd = [eprover_bin]
    cmd.extend(strategy_args(strategy))
    cmd.extend(
        [
            "--free-numbers",
            "-s",
            "-R",
            "-p",
            f"--cpu-limit={timeout_sec}",
            "--memory-limit=10000",
            "--tstp-format",
        ]
    )
    cmd.extend(extra_args or [])
    cmd.append(problem_path)
    return cmd


def run_one_strategy(problem_path, eprover_bin, timeout_sec, extra_args, strategy, wall_timeout):
    cmd = build_cmd(problem_path, eprover_bin, timeout_sec, extra_args, strategy)
    t0 = time.time()
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=wall_timeout,
        )
        elapsed = time.time() - t0
        output = (proc.stdout or "") + "\n" + (proc.stderr or "")
        status_reason = classify_output(output, returncode=proc.returncode)
        return {
            "strategy": strategy,
            "cmd": cmd,
            "solved": status_reason == "solved",
            "returncode": int(proc.returncode),
            "status_reason": status_reason,
            "time_sec": elapsed,
            "stdout_tail": output[-4000:],
        }
    except subprocess.TimeoutExpired as exc:
        elapsed = time.time() - t0
        output = ((exc.stdout or "") if isinstance(exc.stdout, str) else "") + "\n"
        output += ((exc.stderr or "") if isinstance(exc.stderr, str) else "")
        return {
            "strategy": strategy,
            "cmd": cmd,
            "solved": False,
            "returncode": None,
            "status_reason": "timeout",
            "time_sec": elapsed,
            "stdout_tail": output[-4000:],
        }


def run_eprover(problem_path, eprover_bin, timeout_sec, extra_args, strategy, wall_timeout_slack):
    strategies = STRATEGY_ORDER if strategy == "all" else (strategy,)
    wall_timeout = max(timeout_sec + wall_timeout_slack, timeout_sec * 2, 15)
    attempts = [
        run_one_strategy(problem_path, eprover_bin, timeout_sec, extra_args, item, wall_timeout)
        for item in strategies
    ]
    solved_attempts = [attempt for attempt in attempts if attempt["solved"]]
    chosen = solved_attempts[0] if solved_attempts else attempts[0]
    return {**chosen, "attempts": attempts}


def write_topk_problem(path, statements, conjecture, premises):
    conjecture_statement = statements[conjecture]
    first_comma = conjecture_statement.find(",", 4)
    second_comma = conjecture_statement.find(",", first_comma + 1)
    if first_comma < 0 or second_comma < 0:
        raise ValueError(f"malformed conjecture: {conjecture_statement[:80]}")
    conjecture_statement = (
        conjecture_statement[: first_comma + 1]
        + "conjecture"
        + conjecture_statement[second_comma:]
    )
    os.makedirs(osp.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for prem in premises:
            handle.write(statements[prem] + "\n")
        handle.write(conjecture_statement + "\n")


def evaluate_problem(problem, items, record, statements, args):
    ranked_premises = [item["premise"] for item in items]
    result_record = {
        "problem": problem,
        "source_problem": record.get("source_problem"),
        "solved": False,
        "solved_at": None,
        "attempts": [],
    }
    total_time = 0.0
    for k in args.topk:
        selected = ranked_premises[:k]
        problem_path = osp.join(
            args.results_dir, "generated", f"top{k}", f"{problem}.p"
        )
        write_topk_problem(
            problem_path, statements, record["conjecture"], selected
        )
        run = run_eprover(
            problem_path,
            args.eprover_bin,
            args.timeout_sec,
            args.extra_args,
            args.strategy,
            args.wall_timeout_slack,
        )
        retain_problem = args.keep_generated_problems or (
            args.keep_failed_problems
            and run["status_reason"] in {"tptp_parse_error", "bad_eprover_option"}
        )
        if not retain_problem and osp.isfile(problem_path):
            os.remove(problem_path)
        total_time += run["time_sec"]
        result_record["attempts"].append(
            {
                "topk": k,
                "selected_count": len(selected),
                "path": problem_path if retain_problem else None,
                "generated_problem_retained": retain_problem,
                **run,
            }
        )
        if run["solved"] and not result_record["solved"]:
            result_record["solved"] = True
            result_record["solved_at"] = k
        if run["solved"] and args.evaluation_mode == "cascade":
            break
    return result_record, total_time


def main():
    parser = argparse.ArgumentParser(description="Run DeepMath Top-K E prover evaluation from prepared theorem-level rankings.")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--rankings_json", required=True)
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--statements_file", default="statements_all")
    parser.add_argument("--eprover_bin", default="eprover")
    parser.add_argument("--timeout_sec", type=int, default=10)
    parser.add_argument("--topk", nargs="+", type=int, default=[32, 64, 128, 256, 512, 1024])
    parser.add_argument("--extra_args", nargs="*", default=[])
    parser.add_argument("--strategy", choices=["satauto", "auto", "none", "all"], default="satauto")
    parser.add_argument("--wall_timeout_slack", type=int, default=10)
    parser.add_argument(
        "--evaluation_mode",
        choices=["independent", "cascade"],
        default="independent",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max_problems", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--keep_generated_problems", action="store_true")
    parser.add_argument("--keep_failed_problems", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    statements = load_statements(
        osp.join(args.data_root, args.statements_file)
    )
    records = {r["problem"]: r for r in read_jsonl(osp.join(args.data_root, "metadata", "problems.jsonl"))}
    rankings = read_json(args.rankings_json)["rankings"]

    ranking_items = list(rankings.items())
    if args.max_problems > 0:
        ranking_items = ranking_items[:args.max_problems]
    total_problems = len(ranking_items)

    per_problem = []
    stage_counts = Counter()
    solved_count = 0
    total_time = 0.0

    partial_path = osp.join(args.results_dir, "cascade_details.partial.json")
    if args.resume and osp.isfile(partial_path):
        partial = read_json(partial_path)
        required = set(args.topk)
        completed = {}
        for record in partial:
            attempted = {
                int(attempt["topk"]) for attempt in record.get("attempts", [])
            }
            complete = required.issubset(attempted)
            if args.evaluation_mode == "cascade" and record.get("solved"):
                complete = True
            if complete:
                completed[record["problem"]] = record
        per_problem = list(completed.values())
        ranking_items = [
            item for item in ranking_items if item[0] not in completed
        ]
        print(
            f"[resume] completed={len(completed)} "
            f"remaining={len(ranking_items)}",
            flush=True,
        )

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, args.workers)
    ) as executor:
        futures = {
            executor.submit(
                evaluate_problem,
                problem,
                items,
                records[problem],
                statements,
                args,
            ): problem
            for problem, items in ranking_items
        }
        for idx, future in enumerate(
            concurrent.futures.as_completed(futures), start=1
        ):
            result_record, problem_time = future.result()
            total_time += problem_time
            per_problem.append(result_record)
            if result_record["solved"]:
                solved_count += 1
                stage_counts[str(result_record["solved_at"])] += 1
            if idx % 10 == 0 or idx == len(futures):
                write_json(
                    per_problem,
                    osp.join(args.results_dir, "cascade_details.partial.json"),
                )
            print(
                f"[eval {len(per_problem)}/{total_problems}] "
                f"{result_record['problem']} "
                f"solved={result_record['solved']} "
                f"at={result_record['solved_at']}",
                flush=True,
            )

    per_problem.sort(key=lambda item: item["problem"])
    solved_count = sum(int(record["solved"]) for record in per_problem)
    stage_counts = Counter(
        str(record["solved_at"])
        for record in per_problem
        if record["solved_at"] is not None
    )
    total_time = sum(
        attempt["time_sec"]
        for record in per_problem
        for attempt in record["attempts"]
    )
    per_k = {}
    for k in args.topk:
        attempts = [
            attempt
            for record in per_problem
            for attempt in record["attempts"]
            if attempt["topk"] == k
        ]
        solved = sum(int(attempt["solved"]) for attempt in attempts)
        per_k[str(k)] = {
            "evaluated": len(attempts),
            "solved_count": solved,
            "solved_rate": solved / max(1, len(attempts)),
            "solved_rate_wilson95": wilson_ci(solved, len(attempts)),
            "avg_time_sec": sum(a["time_sec"] for a in attempts)
            / max(1, len(attempts)),
            "status_reasons": dict(
                Counter(a["status_reason"] for a in attempts)
            ),
        }

    metrics = {
        "total_problems": total_problems,
        "proved_count": solved_count,
        "proved_rate": solved_count / max(1, len(rankings)),
        "proved_rate_wilson95": wilson_ci(solved_count, len(rankings)),
        "topk": args.topk,
        "timeout_sec": args.timeout_sec,
        "strategy": args.strategy,
        "evaluation_mode": args.evaluation_mode,
        "workers": args.workers,
        "statements_file": args.statements_file,
        "keep_generated_problems": args.keep_generated_problems,
        "keep_failed_problems": args.keep_failed_problems,
        "stage_counts": dict(stage_counts),
        "per_k": per_k,
        "avg_attempt_time_sec": total_time / max(1, sum(len(r["attempts"]) for r in per_problem)),
    }
    write_json(per_problem, osp.join(args.results_dir, "cascade_details.json"))
    write_json(metrics, osp.join(args.results_dir, "cascade_metrics.json"))
    print(f"[eval] wrote {osp.join(args.results_dir, 'cascade_metrics.json')}")
    print(metrics)


if __name__ == "__main__":
    main()
