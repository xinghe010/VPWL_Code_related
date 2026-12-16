import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from .common import atomic_write_json, load_json_or_jsonl, sha256_file


def _normalize_row(row, proof_positive_weight):
    if isinstance(row, dict):
        conjecture = row.get("conjecture", row.get("conj_name"))
        premise = row.get("premise", row.get("prem_name"))
        label = int(row["label"])
        proof_used = int(row.get("proof_used", label == 1))
        pair_weight = float(row.get("pair_weight", 1.0))
    else:
        if len(row) < 3:
            raise ValueError(f"feedback row must have at least 3 fields: {row!r}")
        conjecture, premise, label = row[:3]
        proof_used = int(row[3]) if len(row) >= 4 else int(int(label) == 1)
        pair_weight = float(row[4]) if len(row) >= 5 else 1.0
        label = int(label)
    if not conjecture or not premise or label not in (0, 1):
        raise ValueError(f"invalid feedback row: {row!r}")
    if label == 1 and proof_used:
        pair_weight = max(float(proof_positive_weight), pair_weight)
    return str(conjecture), str(premise), label, proof_used, pair_weight


def load_feedback_rows(path, proof_positive_weight=2.0):
    payload = load_json_or_jsonl(path)
    rows = payload.get("triples", []) if isinstance(payload, dict) else payload
    return [_normalize_row(row, proof_positive_weight) for row in rows]


def load_known_positive_pairs(train_json):
    positives = defaultdict(set)
    for row in load_json_or_jsonl(train_json):
        if isinstance(row, dict):
            conjecture = row.get("conjecture", row.get("conj_name"))
            premise = row.get("premise", row.get("prem_name"))
            label = int(row["label"])
        else:
            conjecture, premise, label = row[:3]
            label = int(label)
        if label == 1:
            positives[str(conjecture)].add(str(premise))
    return positives


def build_cascade_feedback(
    *,
    work_dir,
    round_indices,
    base_train_json,
    output_json,
    bootstrap_feedback_json=None,
    hard_negative_ratio=1.0,
    hard_negative_topn=128,
    proof_positive_weight=2.0,
):
    work_dir = Path(work_dir)
    round_indices = sorted(set(int(value) for value in round_indices))
    if any(value < 0 for value in round_indices):
        raise ValueError("round indices must be non-negative")
    if hard_negative_ratio < 0:
        raise ValueError("hard-negative ratio must be non-negative")
    if hard_negative_topn <= 0:
        raise ValueError("hard-negative topn must be positive")

    positive_weights = {}
    negative_pairs = set()
    proof_sources = defaultdict(list)
    bootstrap_stats = {"rows": 0, "positives": 0, "negatives": 0}
    bootstrap_sha256 = None
    if bootstrap_feedback_json:
        bootstrap_feedback_json = Path(bootstrap_feedback_json)
        bootstrap_sha256 = sha256_file(bootstrap_feedback_json)
        rows = load_feedback_rows(bootstrap_feedback_json, proof_positive_weight)
        bootstrap_stats["rows"] = len(rows)
        for conjecture, premise, label, proof_used, pair_weight in rows:
            pair = (conjecture, premise)
            if label == 1:
                positive_weights[pair] = max(
                    positive_weights.get(pair, 1.0), pair_weight
                )
                bootstrap_stats["positives"] += 1
                proof_sources[pair].append(
                    {"source": "bootstrap", "proof_used": int(proof_used)}
                )
            else:
                negative_pairs.add(pair)
                bootstrap_stats["negatives"] += 1

    problem_to_conjecture = {}
    latest_rankings = {}
    discarded_dependencies = []
    for round_index in round_indices:
        round_dir = work_dir / f"round_{round_index:02d}"
        results_path = round_dir / "cascade" / "cascade_results.json"
        rankings_path = round_dir / "rankings_1024.json"
        if not results_path.is_file() or not rankings_path.is_file():
            raise RuntimeError(f"cascade round {round_index} is incomplete")
        results = json.loads(results_path.read_text(encoding="utf-8"))
        rankings = json.loads(rankings_path.read_text(encoding="utf-8"))
        latest_rankings = rankings
        for problem_name, result in results.items():
            conjecture = str(result["conjecture_name"])
            previous = problem_to_conjecture.setdefault(problem_name, conjecture)
            if previous != conjecture:
                raise RuntimeError(f"conjecture identity changed for {problem_name}")
            if not result.get("proved"):
                continue
            local_candidates = set(rankings.get(problem_name, []))
            for premise in result.get("used_axioms", []):
                if premise not in local_candidates:
                    discarded_dependencies.append(
                        {
                            "round": round_index,
                            "problem": problem_name,
                            "premise": premise,
                            "reason": "not in ranked local candidate universe",
                        }
                    )
                    continue
                pair = (conjecture, premise)
                positive_weights[pair] = max(
                    positive_weights.get(pair, 1.0), float(proof_positive_weight)
                )
                proof_sources[pair].append(
                    {
                        "source": "cascade",
                        "round": round_index,
                        "problem": problem_name,
                        "k": int(result["proved_k"]),
                    }
                )

    if not positive_weights:
        raise RuntimeError("no proof-positive feedback is available")

    known_positives = load_known_positive_pairs(base_train_json)
    positives_by_conjecture = defaultdict(set)
    for conjecture, premise in positive_weights:
        positives_by_conjecture[conjecture].add(premise)

    if latest_rankings:
        for problem_name, conjecture in sorted(problem_to_conjecture.items()):
            positives = positives_by_conjecture.get(conjecture, set())
            if not positives:
                continue
            excluded = positives | known_positives.get(conjecture, set())
            candidates = [
                premise
                for premise in latest_rankings.get(problem_name, [])[:hard_negative_topn]
                if premise not in excluded
            ]
            target = int(math.ceil(len(positives) * hard_negative_ratio))
            negative_pairs.update((conjecture, premise) for premise in candidates[:target])

    negative_pairs.difference_update(positive_weights)
    triples = []
    for (conjecture, premise), pair_weight in sorted(positive_weights.items()):
        triples.append([conjecture, premise, 1, 1, float(pair_weight)])
    for conjecture, premise in sorted(negative_pairs):
        if premise in known_positives.get(conjecture, set()):
            continue
        triples.append([conjecture, premise, 0, 0, 1.0])
    if not any(int(row[2]) == 0 for row in triples):
        raise RuntimeError("no proof-relative hard negatives are available")

    payload = {
        "schema_version": 2,
        "protocol": "cumulative first-success cascade proof feedback",
        "claim_boundary": (
            "The benchmark proof traces are used for transductive feedback. "
            "These rounds are not independent held-out test evaluations."
        ),
        "round_indices": round_indices,
        "bootstrap_feedback_json": (
            str(Path(bootstrap_feedback_json).resolve())
            if bootstrap_feedback_json
            else None
        ),
        "bootstrap_feedback_sha256": bootstrap_sha256,
        "bootstrap_stats": bootstrap_stats,
        "proof_positive_weight": float(proof_positive_weight),
        "hard_negative_ratio": float(hard_negative_ratio),
        "hard_negative_topn": int(hard_negative_topn),
        "positive_count": len(positive_weights),
        "negative_count": sum(1 for row in triples if int(row[2]) == 0),
        "conjecture_count": len({row[0] for row in triples}),
        "triples": triples,
        "proof_sources": {
            f"{conjecture}\t{premise}": sources
            for (conjecture, premise), sources in sorted(proof_sources.items())
        },
        "discarded_dependencies": discarded_dependencies,
    }
    atomic_write_json(payload, output_json)
    print(
        f"[cascade feedback] rounds={round_indices} "
        f"positives={payload['positive_count']} negatives={payload['negative_count']} "
        f"conjectures={payload['conjecture_count']}",
        flush=True,
    )
    return payload


def build_parser():
    parser = argparse.ArgumentParser(
        description="Build weighted cumulative feedback from cascade proofs."
    )
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--round-indices", nargs="*", type=int, default=[])
    parser.add_argument("--base-train-json", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--bootstrap-feedback-json", default=None)
    parser.add_argument("--hard-negative-ratio", type=float, default=1.0)
    parser.add_argument("--hard-negative-topn", type=int, default=128)
    parser.add_argument("--proof-positive-weight", type=float, default=2.0)
    return parser


def main():
    args = build_parser().parse_args()
    build_cascade_feedback(
        work_dir=args.work_dir,
        round_indices=args.round_indices,
        base_train_json=args.base_train_json,
        output_json=args.output_json,
        bootstrap_feedback_json=args.bootstrap_feedback_json,
        hard_negative_ratio=args.hard_negative_ratio,
        hard_negative_topn=args.hard_negative_topn,
        proof_positive_weight=args.proof_positive_weight,
    )


if __name__ == "__main__":
    main()
