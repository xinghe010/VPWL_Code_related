import argparse
import json
import re
import subprocess
import tempfile
import time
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
from .mptp import parse_problem, write_selected_problem


SUCCESS_STATUSES = {
    "Theorem",
    "Unsatisfiable",
    "ContradictoryAxioms",
}
SZS_STATUS_RE = re.compile(r"SZS status\s+([A-Za-z]+)", re.IGNORECASE)
FILE_REFERENCE_RE = re.compile(
    r"file\((?:'[^']*'|\"[^\"]*\"|[^,]+),\s*('(?:[^']|'')*'|[A-Za-z0-9_.$-]+)\)"
)
TIME_PATTERNS = (
    re.compile(r"(?:#|%)\s*Total time\s*:\s*([0-9.]+)", re.IGNORECASE),
    re.compile(r"(?:#|%)\s*User time\s*:\s*([0-9.]+)", re.IGNORECASE),
)


def eprover_version(eprover_bin):
    result = subprocess.run(
        [str(eprover_bin), "--version"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    output = (result.stdout + "\n" + result.stderr).strip()
    return output.splitlines()[0] if output else f"returncode={result.returncode}"


def _proof_section(output):
    matches = list(
        re.finditer(
            r"SZS output start\s+([^\r\n]+)(.*?)(?:SZS output end|\Z)",
            output,
            flags=re.IGNORECASE | re.DOTALL,
        )
    )
    proof_sections = [
        match.group(2)
        for match in matches
        if any(
            marker in match.group(1).lower()
            for marker in ("proof", "refutation", "derivation")
        )
    ]
    return "\n".join(proof_sections) if proof_sections else output


def extract_used_axioms(output, conjecture_name):
    used = set()
    for match in FILE_REFERENCE_RE.finditer(_proof_section(output)):
        name = match.group(1)
        if name.startswith("'") and name.endswith("'"):
            name = name[1:-1].replace("''", "'")
        if name != conjecture_name:
            used.add(name)
    return sorted(used)


def _proof_time(output, fallback):
    for pattern in TIME_PATTERNS:
        match = pattern.search(output)
        if match:
            return float(match.group(1))
    return fallback


def run_eprover(
    problem_file,
    eprover_bin,
    time_limit,
    memory_limit,
    strategy,
    conjecture_name,
):
    command = [str(eprover_bin)]
    if strategy == "satauto":
        command.append("--satauto-schedule")
    elif strategy == "auto":
        command.append("--auto-schedule")
    command.extend(
        [
            "--free-numbers",
            "-s",
            "-R",
            "-p",
            f"--cpu-limit={time_limit}",
            f"--memory-limit={memory_limit}",
            "--tstp-format",
            str(problem_file),
        ]
    )
    started = time.time()
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=time_limit + 15,
            check=False,
        )
        wall_time = time.time() - started
        output = completed.stdout + "\n" + completed.stderr
        statuses = SZS_STATUS_RE.findall(output)
        status = statuses[-1] if statuses else "Unknown"
        proved = (
            status.lower() in {value.lower() for value in SUCCESS_STATUSES}
            or "Proof found!" in output
        )
        return {
            "proved": bool(proved),
            "szs_status": status,
            "proof_time_seconds": _proof_time(output, wall_time),
            "wall_time_seconds": wall_time,
            "return_code": completed.returncode,
            "timed_out": False,
            "used_axioms": (
                extract_used_axioms(output, conjecture_name) if proved else []
            ),
            "error_tail": "" if proved else "\n".join(output.splitlines()[-12:]),
        }
    except subprocess.TimeoutExpired as error:
        wall_time = time.time() - started
        tail = ""
        if error.stdout:
            tail = str(error.stdout)[-2000:]
        return {
            "proved": False,
            "szs_status": "Timeout",
            "proof_time_seconds": wall_time,
            "wall_time_seconds": wall_time,
            "return_code": None,
            "timed_out": True,
            "used_axioms": [],
            "error_tail": tail,
        }
    except Exception as error:
        return {
            "proved": False,
            "szs_status": "Error",
            "proof_time_seconds": 0.0,
            "wall_time_seconds": time.time() - started,
            "return_code": None,
            "timed_out": False,
            "used_axioms": [],
            "error_tail": repr(error),
        }


def evaluate_problem(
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
        "k_results": {},
    }
    with tempfile.TemporaryDirectory(prefix=problem_name + "_", dir=temp_root) as temp:
        for k in k_values:
            selected = ranked[: min(k, len(ranked))]
            problem_file = Path(temp) / f"k_{k}.p"
            write_selected_problem(problem, selected, problem_file)
            current = run_eprover(
                problem_file,
                eprover_bin=eprover_bin,
                time_limit=time_limit,
                memory_limit=memory_limit,
                strategy=strategy,
                conjecture_name=problem.conjecture_name,
            )
            current["selected_count"] = len(selected)
            result["k_results"][str(k)] = current
    return result


def build_fixed_k_summary(results, k_values, total_expected):
    summary = {
        "total_expected": int(total_expected),
        "total_completed": len(results),
        "independent_fixed_k": True,
        "by_k": {},
    }
    for k in k_values:
        solved = sorted(
            problem
            for problem, result in results.items()
            if result["k_results"].get(str(k), {}).get("proved", False)
        )
        low, high = wilson_interval(len(solved), total_expected)
        statuses = Counter(
            result["k_results"].get(str(k), {}).get("szs_status", "Missing")
            for result in results.values()
        )
        proof_times = [
            result["k_results"][str(k)]["proof_time_seconds"]
            for result in results.values()
            if result["k_results"].get(str(k), {}).get("proved", False)
        ]
        summary["by_k"][str(k)] = {
            "solved_count": len(solved),
            "solved_rate": len(solved) / total_expected if total_expected else 0.0,
            "wilson95_low": low,
            "wilson95_high": high,
            "mean_proof_time_solved_seconds": (
                sum(proof_times) / len(proof_times) if proof_times else 0.0
            ),
            "solved_problems": solved,
            "status_counts": dict(sorted(statuses.items())),
        }
    union = set()
    for payload in summary["by_k"].values():
        union.update(payload["solved_problems"])
    summary["union_across_k_count"] = len(union)
    summary["union_across_k_problems"] = sorted(union)
    return summary


def evaluate_rankings(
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
    results_path = output_dir / "evaluation_results.json"
    manifest_path = output_dir / "evaluation_manifest.json"

    rankings = json.loads(Path(rankings_path).read_text(encoding="utf-8"))
    problems = load_json_or_jsonl(test_problems)
    if isinstance(problems, dict):
        problems = list(problems)
    if problem_limit is not None:
        problems = problems[:problem_limit]

    manifest = {
        "schema_version": 1,
        "evaluation": "independent fixed-K E Prover runs",
        "k_values": list(k_values),
        "time_limit_seconds_per_problem_per_k": int(time_limit),
        "memory_limit_mb": int(memory_limit),
        "strategy": strategy,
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
                "existing evaluation output uses a different protocol; choose a new output dir"
            )
    atomic_write_json(manifest, manifest_path)

    results = {}
    if resume and results_path.is_file():
        results = json.loads(results_path.read_text(encoding="utf-8"))
    pending = [name for name in problems if name not in results]
    missing_rankings = [name for name in problems if name not in rankings]
    if missing_rankings:
        raise RuntimeError(f"rankings missing {len(missing_rankings)} test problems")

    print(
        f"[eval] problems={len(problems)} pending={len(pending)} workers={workers} "
        f"K={list(k_values)} time={time_limit}s each (independent)",
        flush=True,
    )
    completed_count = len(results)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                evaluate_problem,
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
                raise RuntimeError(f"evaluation failed for {name}: {error}") from error
            completed_count += 1
            flags = " ".join(
                f"K{k}={'Y' if results[name]['k_results'][str(k)]['proved'] else 'N'}"
                for k in k_values
            )
            print(
                f"[eval {completed_count}/{len(problems)}] {name}: {flags}",
                flush=True,
            )
            atomic_write_json(results, results_path)

    summary = build_fixed_k_summary(results, k_values, len(problems))
    summary["protocol"] = manifest
    atomic_write_json(summary, output_dir / "fixed_k_summary.json")
    try:
        temp_root.rmdir()
    except OSError:
        pass
    for k in k_values:
        item = summary["by_k"][str(k)]
        print(
            f"[result] Top-{k}: {item['solved_count']}/{len(problems)} "
            f"({item['solved_rate']:.2%})",
            flush=True,
        )
    return summary


def build_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate every requested Top-K independently with E Prover."
    )
    parser.add_argument("--rankings", required=True)
    parser.add_argument("--chainy-dir", required=True)
    parser.add_argument("--test-problems", required=True)
    parser.add_argument("--eprover-bin", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--k-values", nargs="+", type=int, default=[64, 128, 256, 512, 1024]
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
    evaluate_rankings(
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

