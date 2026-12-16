import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from .common import atomic_write_json, load_json_or_jsonl, parse_k_values


def load_known_positive_pairs(train_json):
    positives = defaultdict(set)
    for conjecture, premise, label in load_json_or_jsonl(train_json):
        if int(label) == 1:
            positives[conjecture].add(premise)
    return positives


def build_feedback_corpus(
    *,
    work_dir,
    through_round,
    base_train_json,
    output_json,
    k_values,
    hard_negative_ratio=1.0,
    hard_negative_topn=256,
    feedback_source="first_success_k",
):
    work_dir = Path(work_dir)
    k_values = parse_k_values(k_values)
    if feedback_source not in {"first_success_k", "all_successful_k"}:
        raise ValueError(f"unsupported feedback source: {feedback_source}")
    proof_positives = defaultdict(set)
    proof_sources = defaultdict(list)
    problem_to_conjecture = {}
    discarded_dependencies = []

    for round_index in range(1, through_round + 1):
        round_dir = work_dir / f"round_{round_index:02d}"
        results_path = round_dir / "fixed_k" / "evaluation_results.json"
        rankings_path = round_dir / "rankings_1024.json"
        if not results_path.is_file() or not rankings_path.is_file():
            raise RuntimeError(f"round {round_index} is incomplete")
        results = json.loads(results_path.read_text(encoding="utf-8"))
        rankings = json.loads(rankings_path.read_text(encoding="utf-8"))
        for problem_name, result in results.items():
            conjecture = result["conjecture_name"]
            previous = problem_to_conjecture.setdefault(problem_name, conjecture)
            if previous != conjecture:
                raise RuntimeError(f"conjecture identity changed for {problem_name}")
            local_candidates = set(rankings.get(problem_name, []))
            accepted_for_problem = False
            for k in k_values:
                k_result = result["k_results"].get(str(k), {})
                if not k_result.get("proved", False):
                    continue
                accepted_at_k = False
                for premise in k_result.get("used_axioms", []):
                    if premise not in local_candidates:
                        discarded_dependencies.append(
                            {
                                "round": round_index,
                                "problem": problem_name,
                                "k": k,
                                "premise": premise,
                                "reason": "not in ranked local candidate universe",
                            }
                        )
                        continue
                    proof_positives[conjecture].add(premise)
                    accepted_at_k = True
                    proof_sources[(conjecture, premise)].append(
                        {"round": round_index, "problem": problem_name, "k": k}
                    )
                if accepted_at_k:
                    accepted_for_problem = True
                if accepted_for_problem and feedback_source == "first_success_k":
                    break

    if not proof_positives:
        raise RuntimeError(
            "no proof dependencies were extracted; feedback training would be empty"
        )

    known_positives = load_known_positive_pairs(base_train_json)
    latest_rankings = json.loads(
        (work_dir / f"round_{through_round:02d}" / "rankings_1024.json").read_text(
            encoding="utf-8"
        )
    )
    hard_negatives = defaultdict(set)
    for problem_name, conjecture in sorted(problem_to_conjecture.items()):
        positives = proof_positives.get(conjecture, set())
        if not positives:
            continue
        excluded = positives | known_positives.get(conjecture, set())
        candidates = [
            premise
            for premise in latest_rankings.get(problem_name, [])[:hard_negative_topn]
            if premise not in excluded
        ]
        target = int(math.ceil(len(positives) * hard_negative_ratio))
        hard_negatives[conjecture].update(candidates[:target])

    triples = []
    for conjecture in sorted(proof_positives):
        for premise in sorted(proof_positives[conjecture]):
            triples.append([conjecture, premise, 1])
        for premise in sorted(hard_negatives.get(conjecture, set())):
            triples.append([conjecture, premise, 0])
    if not any(int(item[2]) == 0 for item in triples):
        raise RuntimeError("no proof-relative hard negatives could be constructed")

    payload = {
        "schema_version": 1,
        "through_round": int(through_round),
        "label_semantics": {
            "positive": (
                "premise cited in the selected E Prover feedback proof; by default "
                "this is the smallest successful fixed K per theorem and round"
            ),
            "negative": (
                "high-ranked premise not cited by the observed proofs; this is a "
                "proof-relative hard negative, not a claim of logical uselessness"
            ),
        },
        "k_values": list(k_values),
        "hard_negative_ratio": float(hard_negative_ratio),
        "hard_negative_topn": int(hard_negative_topn),
        "feedback_source": feedback_source,
        "positive_count": sum(len(values) for values in proof_positives.values()),
        "negative_count": sum(len(values) for values in hard_negatives.values()),
        "conjecture_count": len(proof_positives),
        "triples": triples,
        "positive_by_conjecture": {
            key: sorted(value) for key, value in sorted(proof_positives.items())
        },
        "hard_negative_by_conjecture": {
            key: sorted(value) for key, value in sorted(hard_negatives.items())
        },
        "proof_sources": {
            f"{conjecture}\t{premise}": sources
            for (conjecture, premise), sources in sorted(proof_sources.items())
        },
        "discarded_dependencies": discarded_dependencies,
    }
    atomic_write_json(payload, output_json)
    print(
        f"[feedback] rounds=1..{through_round} positives={payload['positive_count']} "
        f"hard_negatives={payload['negative_count']} conjectures={payload['conjecture_count']}",
        flush=True,
    )
    return payload


def build_parser():
    parser = argparse.ArgumentParser(description="Build cumulative E-proof feedback pairs.")
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--through-round", required=True, type=int)
    parser.add_argument("--base-train-json", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument(
        "--k-values", nargs="+", type=int, default=[64, 128, 256, 512, 1024]
    )
    parser.add_argument("--hard-negative-ratio", type=float, default=1.0)
    parser.add_argument("--hard-negative-topn", type=int, default=256)
    parser.add_argument(
        "--feedback-source",
        choices=("first_success_k", "all_successful_k"),
        default="first_success_k",
    )
    return parser


def main():
    args = build_parser().parse_args()
    build_feedback_corpus(
        work_dir=args.work_dir,
        through_round=args.through_round,
        base_train_json=args.base_train_json,
        output_json=args.output_json,
        k_values=args.k_values,
        hard_negative_ratio=args.hard_negative_ratio,
        hard_negative_topn=args.hard_negative_topn,
        feedback_source=args.feedback_source,
    )


if __name__ == "__main__":
    main()
