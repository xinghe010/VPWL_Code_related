import argparse
import concurrent.futures
import hashlib
import json
import os
import os.path as osp
import shutil
from collections import Counter

from .evaluate_eprover_deepmath import evaluate_problem
from .io import load_statements, read_json, write_json
from .statistics_utils import wilson_ci


def _sha256(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_manifest(args):
    statements_path = osp.abspath(
        osp.join(args.data_root, args.statements_file)
    )
    rankings_path = osp.abspath(args.rankings_jsonl)
    eprover_path = (
        osp.abspath(args.eprover_bin)
        if osp.isfile(args.eprover_bin)
        else shutil.which(args.eprover_bin)
    )
    if not eprover_path:
        raise FileNotFoundError(f"E Prover executable not found: {args.eprover_bin}")
    eprover_path = osp.abspath(eprover_path)
    return {
        "protocol": "deepmath_controlled_eprover_v1",
        "rankings": {
            "path": rankings_path,
            "sha256": _sha256(rankings_path),
        },
        "statements": {
            "path": statements_path,
            "sha256": _sha256(statements_path),
        },
        "eprover": {
            "path": eprover_path,
            "sha256": _sha256(eprover_path),
        },
        "topk": list(args.topk),
        "timeout_sec": args.timeout_sec,
        "wall_timeout_slack": args.wall_timeout_slack,
        "strategy": args.strategy,
        "evaluation_mode": args.evaluation_mode,
        "extra_args": list(args.extra_args),
        "workers": args.workers,
        "max_problems": args.max_problems,
        "keep_generated_problems": args.keep_generated_problems,
        "keep_failed_problems": args.keep_failed_problems,
    }


def _records(path, completed, max_problems=0):
    seen = 0
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            seen += 1
            if max_problems > 0 and seen > max_problems:
                break
            if record["problem"] not in completed:
                yield record


def main():
    parser = argparse.ArgumentParser(
        description="Bounded-memory E Prover evaluation for ranking JSONL."
    )
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--rankings_jsonl", required=True)
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--statements_file", default="statements_all")
    parser.add_argument("--eprover_bin", default="eprover")
    parser.add_argument("--timeout_sec", type=int, default=10)
    parser.add_argument(
        "--topk", nargs="+", type=int,
        default=[32, 64, 128, 256, 512, 1024],
    )
    parser.add_argument("--extra_args", nargs="*", default=[])
    parser.add_argument(
        "--strategy", choices=["satauto", "auto", "none", "all"],
        default="satauto",
    )
    parser.add_argument("--wall_timeout_slack", type=int, default=10)
    parser.add_argument(
        "--evaluation_mode", choices=["independent", "cascade"],
        default="independent",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--keep_generated_problems", action="store_true")
    parser.add_argument("--keep_failed_problems", action="store_true")
    parser.add_argument("--max_problems", type=int, default=0)
    args = parser.parse_args()
    os.makedirs(args.results_dir, exist_ok=True)
    details_path = osp.join(args.results_dir, "cascade_details.json")
    metrics_path = osp.join(args.results_dir, "cascade_metrics.json")
    partial_path = osp.join(args.results_dir, "cascade_details.partial.json")
    manifest_path = osp.join(args.results_dir, "eprover_run_manifest.json")
    current_manifest = _run_manifest(args)
    existing_outputs = any(
        osp.isfile(path) for path in (details_path, metrics_path, partial_path)
    )
    if args.resume and osp.isfile(manifest_path):
        previous_manifest = read_json(manifest_path)
        if previous_manifest != current_manifest:
            raise ValueError(
                "Existing E Prover results were produced by a different "
                "ranking, prover binary, statement corpus, Top-K list, or "
                "resource configuration. Use a new results directory or "
                "remove the old controlled result directory explicitly."
            )
    elif args.resume and existing_outputs:
        raise ValueError(
            "Existing E Prover outputs have no verifiable run manifest. "
            "They are not reused by the publishable protocol; use a new "
            "results directory or remove that old result directory."
        )
    write_json(current_manifest, manifest_path)
    if args.resume and osp.isfile(details_path) and osp.isfile(metrics_path):
        print(
            f"[resume] verified completed E Prover result: {args.results_dir}",
            flush=True,
        )
        return

    statements = load_statements(
        osp.join(args.data_root, args.statements_file)
    )
    per_problem = []
    completed = set()
    resume_path = ""
    if args.resume and osp.isfile(partial_path):
        resume_path = partial_path
    elif args.resume and osp.isfile(details_path):
        resume_path = details_path
    if resume_path:
        partial = read_json(resume_path)
        required = set(args.topk)
        for record in partial:
            attempted = {
                int(attempt["topk"]) for attempt in record.get("attempts", [])
            }
            complete = required.issubset(attempted)
            if args.evaluation_mode == "cascade" and record.get("solved"):
                complete = True
            if complete:
                per_problem.append(record)
                completed.add(record["problem"])
        print(f"[resume] completed={len(completed)}", flush=True)

    with open(args.rankings_jsonl, "r", encoding="utf-8") as handle:
        total_problems = sum(1 for line in handle if line.strip())
    if args.max_problems > 0:
        total_problems = min(total_problems, args.max_problems)
    iterator = iter(
        _records(args.rankings_jsonl, completed, args.max_problems)
    )
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, args.workers)
    ) as executor:
        pending = {}

        def submit_one():
            try:
                record = next(iterator)
            except StopIteration:
                return False
            future = executor.submit(
                evaluate_problem,
                record["problem"],
                record["items"],
                {"source_problem": record["problem"], "conjecture": record["conjecture"]},
                statements,
                args,
            )
            pending[future] = record["problem"]
            return True

        for _ in range(max(1, args.workers) * 2):
            if not submit_one():
                break
        while pending:
            done, _ = concurrent.futures.wait(
                pending,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            for future in done:
                pending.pop(future)
                result, _ = future.result()
                per_problem.append(result)
                if len(per_problem) % 10 == 0 or len(per_problem) == total_problems:
                    write_json(per_problem, partial_path)
                print(
                    f"[eval {len(per_problem)}/{total_problems}] "
                    f"{result['problem']} solved={result['solved']} "
                    f"at={result['solved_at']}",
                    flush=True,
                )
                submit_one()

    per_problem.sort(key=lambda item: item["problem"])
    solved_count = sum(int(record["solved"]) for record in per_problem)
    per_k = {}
    for k in args.topk:
        attempts = [
            attempt
            for record in per_problem
            for attempt in record["attempts"]
            if int(attempt["topk"]) == k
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
    all_attempts = [
        attempt for record in per_problem for attempt in record["attempts"]
    ]
    metrics = {
        "total_problems": total_problems,
        "proved_count": solved_count,
        "proved_rate": solved_count / max(1, total_problems),
        "proved_rate_wilson95": wilson_ci(solved_count, total_problems),
        "topk": args.topk,
        "timeout_sec": args.timeout_sec,
        "strategy": args.strategy,
        "evaluation_mode": args.evaluation_mode,
        "workers": args.workers,
        "statements_file": args.statements_file,
        "keep_generated_problems": args.keep_generated_problems,
        "keep_failed_problems": args.keep_failed_problems,
        "run_manifest": current_manifest,
        "stage_counts": dict(Counter(
            str(record["solved_at"])
            for record in per_problem
            if record["solved_at"] is not None
        )),
        "per_k": per_k,
        "avg_attempt_time_sec": sum(a["time_sec"] for a in all_attempts)
        / max(1, len(all_attempts)),
    }
    write_json(per_problem, details_path)
    write_json(metrics, metrics_path)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
