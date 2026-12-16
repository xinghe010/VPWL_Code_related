import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eprover_experiment.common import atomic_write_json, load_json_or_jsonl, sha256_file
from eprover_experiment.mptp import parse_problem, problem_corpus_sha256
from lpwl_v72.protocol import load_pairs, resolve_split_file


def audit_unseen_atp(data_root, chainy_dir, test_problems):
    data_root = Path(data_root)
    chainy_dir = Path(chainy_dir)
    test_problems = Path(test_problems)
    problem_ids = load_json_or_jsonl(test_problems)
    if isinstance(problem_ids, dict):
        problem_ids = list(problem_ids)
    problem_ids = [str(item) for item in problem_ids]
    if not problem_ids or len(problem_ids) != len(set(problem_ids)):
        raise RuntimeError("ATP test problem IDs must be non-empty and unique")

    pairs = {
        split: load_pairs(resolve_split_file(str(data_root), split))
        for split in ("train", "valid", "test")
    }
    conjectures = {
        split: {str(item[0]) for item in rows} for split, rows in pairs.items()
    }
    overlaps = {
        f"{left}_{right}": sorted(conjectures[left] & conjectures[right])
        for left, right in (("train", "valid"), ("train", "test"), ("valid", "test"))
    }
    if any(overlaps.values()):
        raise RuntimeError(
            "classification split has conjecture leakage: "
            + ", ".join(f"{name}={len(values)}" for name, values in overlaps.items())
        )
    if set(problem_ids) != conjectures["test"]:
        missing_from_atp = sorted(conjectures["test"] - set(problem_ids))
        missing_from_classification = sorted(set(problem_ids) - conjectures["test"])
        raise RuntimeError(
            "ATP and classification test conjectures differ: "
            f"classification_only={missing_from_atp[:10]} "
            f"atp_only={missing_from_classification[:10]}"
        )

    pairs_by_conjecture = {}
    for conjecture, premise, label in pairs["test"]:
        pairs_by_conjecture.setdefault(str(conjecture), []).append(
            (str(premise), int(label))
        )
    missing_candidates = []
    parsed = []
    total_axioms = 0
    for index, problem_id in enumerate(problem_ids, start=1):
        problem = parse_problem(problem_id, chainy_dir)
        if problem.conjecture_name != problem_id:
            raise RuntimeError(
                f"problem/conjecture ID mismatch: {problem_id} != {problem.conjecture_name}"
            )
        total_axioms += len(problem.axioms)
        for premise, label in pairs_by_conjecture[problem_id]:
            if premise not in problem.axioms:
                missing_candidates.append(
                    {"problem": problem_id, "premise": premise, "label": label}
                )
        parsed.append(
            {
                "problem": problem_id,
                "conjecture": problem.conjecture_name,
                "candidate_axioms": len(problem.axioms),
                "labeled_pairs": len(pairs_by_conjecture[problem_id]),
                "positive_pairs": sum(
                    label for _, label in pairs_by_conjecture[problem_id]
                ),
            }
        )
        if index % 25 == 0 or index == len(problem_ids):
            print(f"[ATP audit] parsed {index}/{len(problem_ids)}", flush=True)
    if missing_candidates:
        raise RuntimeError(
            f"{len(missing_candidates)} classification premises are absent from the "
            f"matching chainy candidate pool: {missing_candidates[:5]}"
        )

    return {
        "status": "ok",
        "protocol": "same unseen-conjecture test for classification, ranking, and ATP",
        "problem_count": len(problem_ids),
        "test_pair_count": len(pairs["test"]),
        "positive_test_pairs": sum(int(item[2]) for item in pairs["test"]),
        "candidate_axiom_count": total_axioms,
        "test_problem_ids_equal_test_conjectures": True,
        "zero_conjecture_overlap": True,
        "all_labeled_premises_in_chainy_candidates": True,
        "test_problems_sha256": sha256_file(test_problems),
        "chainy_problem_corpus_sha256": problem_corpus_sha256(
            problem_ids, chainy_dir
        ),
        "split_sha256": {
            split: sha256_file(resolve_split_file(str(data_root), split))
            for split in ("train", "valid", "test")
        },
        "problem_preview": parsed[:5],
    }


def build_parser():
    parser = argparse.ArgumentParser(
        description="Audit that classification, ranking, and ATP use one unseen test set."
    )
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--chainy-dir", required=True)
    parser.add_argument("--test-problems", required=True)
    parser.add_argument("--output-json", required=True)
    return parser


def main():
    args = build_parser().parse_args()
    payload = audit_unseen_atp(
        data_root=args.data_root,
        chainy_dir=args.chainy_dir,
        test_problems=args.test_problems,
    )
    atomic_write_json(payload, args.output_json)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
