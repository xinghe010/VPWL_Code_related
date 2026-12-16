import argparse
import json

from eprover_experiment.mptp import parse_problem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chainy-dir", required=True)
    parser.add_argument("--test-problems", required=True)
    args = parser.parse_args()
    with open(args.test_problems, "r", encoding="utf-8") as handle:
        problems = json.load(handle)
    failures = []
    axiom_counts = []
    for problem_name in problems:
        try:
            problem = parse_problem(problem_name, args.chainy_dir)
            axiom_counts.append(len(problem.axioms))
        except Exception as error:
            failures.append({"problem": problem_name, "error": repr(error)})
    print(
        json.dumps(
            {
                "total": len(problems),
                "parsed": len(axiom_counts),
                "failed": len(failures),
                "min_axioms": min(axiom_counts) if axiom_counts else None,
                "max_axioms": max(axiom_counts) if axiom_counts else None,
                "failure_preview": failures[:10],
            },
            indent=2,
        )
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

