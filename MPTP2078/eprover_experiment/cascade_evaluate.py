import argparse
import json
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .common import (
    atomic_write_json,
    hash_payload,
    load_json_or_jsonl,
    parse_k_values,
    sha256_file,
    wilson_interval,
)
from .evaluate import eprover_version, run_eprover
from .mptp import parse_problem, write_selected_problem


def evaluate_problem_cascade(
    problem_name,
    ranking,
    chainy_dir,
    eprover_bin,
    k_values,
    time_limit,
    memory_limit,
    strategy,
    temp_root,
):
    problem = parse_problem(problem_name, chainy_dir)
    ranked = []
    seen = set()
    for name in ranking:
        if name in problem.axioms and name not in seen:
            seen.add(name)
            ranked.append(name)
    if not ranked:
        raise RuntimeError(f"{problem_name}: ranking has no local candidate axioms")

    result = {
        "conjecture_name": problem.conjecture_name,
        "candidate_count": len(problem.axioms),
        "ranked_local_count": len(ranked),
        "proved": False,
        "proved_stage": None,
        "proved_k": None,
        "proved_K": None,
        "proof_time_seconds": None,
        "used_axioms": [],
        "selected_count": None,
        "attempts": {},
    }
    with tempfile.TemporaryDirectory(prefix=problem_name + "_", dir=temp_root) as temp:
        for stage, k in enumerate(k_values, start=1):
            selected = ranked[: min(k, len(ranked))]
            problem_file = Path(temp) / f"stage_{stage}_k_{k}.p"
            write_selected_problem(problem, selected, problem_file)
            attempt = run_eprover(
                problem_file,
                eprover_bin=eprover_bin,
                time_limit=time_limit,
                memory_limit=memory_limit,
                strategy=strategy,
                conjecture_name=problem.conjecture_name,
            )
            attempt["selected_count"] = len(selected)
            result["attempts"][str(k)] = attempt
            if attempt["proved"]:
                result.update(
                    {
                        "proved": True,
                        "proved_stage": stage,
                        "proved_k": k,
                        "proved_K": k,
                        "proof_time_seconds": attempt["proof_time_seconds"],
                        "used_axioms": attempt["used_axioms"],
                        "selected_count": len(selected),
                    }
                )
                break
    return result


def build_cascade_summary(results, k_values, total_expected):
    k_values = parse_k_values(k_values)
    solved = sorted(name for name, value in results.items() if value.get("proved"))
    stage_counts = {
        str(k): sum(
            1
            for value in results.values()
            if value.get("proved") and int(value.get("proved_k")) == k
        )
        for k in k_values
    }
    prefix_counts = {}
    for k in k_values:
        prefix_counts[str(k)] = sum(
            1
            for value in results.values()
            if value.get("proved") and int(value.get("proved_k")) <= k
        )
    low, high = wilson_interval(len(solved), total_expected)
    successful_times = [
        float(value["proof_time_seconds"])
        for value in results.values()
        if value.get("proved") and value.get("proof_time_seconds") is not None
    ]
    successful_k = [
        int(value["proved_k"])
        for value in results.values()
        if value.get("proved")
    ]
    use_ratios = [
        len(value.get("used_axioms", [])) / max(1, int(value["selected_count"]))
        for value in results.values()
        if value.get("proved") and value.get("selected_count") is not None
    ]
    final_statuses = Counter()
    for value in results.values():
        attempts = value.get("attempts", {})
        if not attempts:
            final_statuses["Missing"] += 1
            continue
        final_attempt = list(attempts.values())[-1]
        final_statuses[final_attempt.get("szs_status", "Unknown")] += 1
    return {
        "total_expected": int(total_expected),
        "total_completed": len(results),
        "evaluation_mode": "cascade_first_success",
        "k_values": list(k_values),
        "proved_count": len(solved),
        "proved_rate": len(solved) / total_expected if total_expected else 0.0,
        "wilson95_low": low,
        "wilson95_high": high,
        "stage_counts": stage_counts,
        "cascade_prefix_counts": prefix_counts,
        "solved_problems": solved,
        "mean_successful_stage_time_seconds": (
            sum(successful_times) / len(successful_times) if successful_times else 0.0
        ),
        "mean_successful_k": (
            sum(successful_k) / len(successful_k) if successful_k else 0.0
        ),
        "mean_used_over_selected": (
            sum(use_ratios) / len(use_ratios) if use_ratios else 0.0
        ),
        "final_status_counts": dict(sorted(final_statuses.items())),
    }


def evaluate_rankings_cascade(
    *,
    rankings_path,
    chainy_dir,
    test_problems,
    eprover_bin,
    output_dir,
    k_values,
    time_limit=10,
    memory_limit=10000,
    strategy="satauto",
    workers=1,
    problem_limit=None,
    resume=False,
):
    k_values = parse_k_values(k_values)
    if workers <= 0:
        raise ValueError("workers must be positive")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    temp_root = output_dir / "temp"
    temp_root.mkdir(exist_ok=True)
    results_path = output_dir / "cascade_results.json"
    manifest_path = output_dir / "cascade_manifest.json"

    rankings = json.loads(Path(rankings_path).read_text(encoding="utf-8"))
    problems = load_json_or_jsonl(test_problems)
    if isinstance(problems, dict):
        problems = list(problems)
    if problem_limit is not None:
        problems = problems[:problem_limit]
    missing_rankings = [name for name in problems if name not in rankings]
    if missing_rankings:
        raise RuntimeError(f"rankings missing {len(missing_rankings)} test problems")

    manifest = {
        "schema_version": 1,
        "evaluation": "sequential cascade; stop at first successful K",
        "logical_note": (
            "Entailment is monotone under premise addition, but finite-time prover "
            "success is not assumed to be monotone."
        ),
        "k_values": list(k_values),
        "time_limit_seconds_per_attempt": int(time_limit),
        "memory_limit_mb": int(memory_limit),
        "strategy": strategy,
        "workers": int(workers),
        "problem_count": len(problems),
        "test_problems_sha256": sha256_file(test_problems),
        "rankings_sha256": sha256_file(rankings_path),
        "eprover_sha256": sha256_file(eprover_bin),
        "eprover_version": eprover_version(eprover_bin),
    }
    manifest["protocol_sha256"] = hash_payload(manifest)
    if manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("protocol_sha256") != manifest["protocol_sha256"]:
            raise RuntimeError(
                "existing cascade output uses a different protocol; choose a new output dir"
            )
    atomic_write_json(manifest, manifest_path)

    results = {}
    if resume and results_path.is_file():
        results = json.loads(results_path.read_text(encoding="utf-8"))
    pending = [name for name in problems if name not in results]
    print(
        f"[cascade] problems={len(problems)} pending={len(pending)} workers={workers} "
        f"K={list(k_values)} time={time_limit}s per attempted stage",
        flush=True,
    )
    completed_count = len(results)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                evaluate_problem_cascade,
                name,
                rankings[name],
                chainy_dir,
                eprover_bin,
                k_values,
                time_limit,
                memory_limit,
                strategy,
                str(temp_root),
            ): name
            for name in pending
        }
        for future in as_completed(futures):
            name = futures[future]
            try:
                results[name] = future.result()
            except Exception as error:
                for other in futures:
                    other.cancel()
                atomic_write_json(results, results_path)
                raise RuntimeError(f"cascade evaluation failed for {name}: {error}") from error
            completed_count += 1
            current = results[name]
            outcome = f"K={current['proved_k']}" if current["proved"] else "not proved"
            print(
                f"[cascade {completed_count}/{len(problems)}] {name}: {outcome}",
                flush=True,
            )
            atomic_write_json(results, results_path)

    summary = build_cascade_summary(results, k_values, len(problems))
    summary["protocol"] = manifest
    atomic_write_json(summary, output_dir / "cascade_summary.json")
    try:
        temp_root.rmdir()
    except OSError:
        pass
    print(
        f"[cascade result] proved={summary['proved_count']}/{len(problems)} "
        f"stages={summary['stage_counts']}",
        flush=True,
    )
    return summary


def build_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate MPTP2078 rankings with the historical first-success cascade."
    )
    parser.add_argument("--rankings", required=True)
    parser.add_argument("--chainy-dir", required=True)
    parser.add_argument("--test-problems", required=True)
    parser.add_argument("--eprover-bin", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--k-values", nargs="+", type=int, default=[32, 64, 128, 256, 512, 1024]
    )
    parser.add_argument("--time-limit", type=int, default=10)
    parser.add_argument("--memory-limit", type=int, default=10000)
    parser.add_argument("--strategy", choices=("satauto", "auto", "none"), default="satauto")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--problem-limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    return parser


def main():
    args = build_parser().parse_args()
    evaluate_rankings_cascade(
        rankings_path=args.rankings,
        chainy_dir=args.chainy_dir,
        test_problems=args.test_problems,
        eprover_bin=args.eprover_bin,
        output_dir=args.output_dir,
        k_values=args.k_values,
        time_limit=args.time_limit,
        memory_limit=args.memory_limit,
        strategy=args.strategy,
        workers=args.workers,
        problem_limit=args.problem_limit,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
