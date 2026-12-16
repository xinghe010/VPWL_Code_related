import argparse
import json
import os.path as osp
import time
from collections import Counter, defaultdict

from .method_contract import (
    REL_COMPLEMENT,
    REL_EQUALITY_REWRITE,
    REL_NAMES,
    REL_UNIFIABLE,
    SIM_RELATIONS,
)


def _quantile(values, fraction):
    if not values:
        return 0.0
    ordered = sorted(values)
    position = int(round(fraction * (len(ordered) - 1)))
    return float(ordered[position])


def _size_bin(total_nodes):
    if total_nodes <= 32:
        return "nodes_1_32"
    if total_nodes <= 64:
        return "nodes_33_64"
    if total_nodes <= 128:
        return "nodes_65_128"
    return "nodes_129_plus"


def _read_examples(path):
    with open(path, "r", encoding="utf-8") as handle:
        text = handle.read().strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line]


def _triple(example):
    if isinstance(example, dict):
        return example["conj_name"], example["prem_name"], int(example["label"])
    return example[0], example[1], int(example[2])


def _as_list(value):
    return value.tolist() if hasattr(value, "tolist") else list(value)


def _slot_edge_counts_by_relation(slot_s, slot_t, join_rel):
    """Count the implicit biclique edges represented by each relation."""
    source_counts = Counter(int(slot) for slot in _as_list(slot_s))
    target_counts = Counter(int(slot) for slot in _as_list(slot_t))
    output = Counter()
    for slot, relation in enumerate(_as_list(join_rel)):
        output[int(relation)] += source_counts[slot] * target_counts[slot]
    return output


def main():
    parser = argparse.ArgumentParser(
        description="Audit proof-witness coverage, density, and join compression."
    )
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--statements_file", default="statements")
    parser.add_argument("--conjecture_statements_file", default="")
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--max_examples", type=int, default=0)
    parser.add_argument("--legacy_variable_names", action="store_true")
    parser.add_argument(
        "--allow_parse_skips",
        action="store_true",
        help="Diagnostic mode only; publishable audits fail on every parse error.",
    )
    args = parser.parse_args()

    from .formula_parser import fof_formula_transformer
    from .graph import Graph
    from .unification_feature import build_exact_join_witness
    from .utils import Statements

    statements = Statements(osp.join(args.data_root, args.statements_file))
    conjecture_statements = Statements(
        osp.join(args.data_root, args.conjecture_statements_file)
        if args.conjecture_statements_file
        else osp.join(args.data_root, args.statements_file)
    )
    examples = _read_examples(
        osp.join(args.data_root, args.split, "raw", f"{args.split}.json")
    )
    if args.max_examples > 0:
        examples = examples[:args.max_examples]

    by_label = {
        0: {"examples": 0, "complement": 0, "unifiable": 0, "equality": 0},
        1: {"examples": 0, "complement": 0, "unifiable": 0, "equality": 0},
    }
    relation_edges = Counter()
    relation_density = defaultdict(list)
    residual_counts = []
    implicit_similarity_counts = []
    membership_counts = []
    construction_ms = []
    size_bins = defaultdict(lambda: {
        "examples": 0,
        "positive": 0,
        "positive_complement": 0,
        "negative": 0,
        "negative_complement": 0,
        "construction_ms": [],
    })
    skipped = 0
    parse_failures = []

    for index, example in enumerate(examples, start=1):
        conj_name, prem_name, label = _triple(example)
        try:
            conj_graph = Graph(
                fof_formula_transformer(conjecture_statements[conj_name]),
                rename=False,
            ).graph
            prem_graph = Graph(
                fof_formula_transformer(statements[prem_name]), rename=False
            ).graph
        except Exception as error:
            if not args.allow_parse_skips:
                raise RuntimeError(
                    "proof-witness audit cannot skip malformed examples; "
                    f"index={index} conjecture={conj_name} premise={prem_name}: {error}"
                ) from error
            skipped += 1
            parse_failures.append({
                "index": index,
                "conjecture": conj_name,
                "premise": prem_name,
                "error": str(error),
            })
            continue

        started = time.perf_counter()
        witness = build_exact_join_witness(
            conj_graph,
            prem_graph,
            standardize_apart=not args.legacy_variable_names,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        construction_ms.append(elapsed_ms)

        residual_relations = _as_list(witness["residual_edge_type"])
        has_complement = REL_COMPLEMENT in residual_relations
        has_unifiable = REL_UNIFIABLE in residual_relations
        has_equality = REL_EQUALITY_REWRITE in residual_relations
        by_label[label]["examples"] += 1
        by_label[label]["complement"] += int(has_complement)
        by_label[label]["unifiable"] += int(has_unifiable)
        by_label[label]["equality"] += int(has_equality)

        implicit_by_relation = _slot_edge_counts_by_relation(
            witness["join_slot_s"],
            witness["join_slot_t"],
            witness["join_rel"],
        )
        similarity_edges = sum(implicit_by_relation.values())
        residual_counts.append(len(residual_relations))
        implicit_similarity_counts.append(similarity_edges)
        membership_counts.append(
            int(witness["join_node_s"].numel() + witness["join_node_t"].numel())
        )
        pair_space = max(1, len(conj_graph) * len(prem_graph))
        per_relation = Counter(residual_relations)
        per_relation.update(implicit_by_relation)
        for relation in range(len(REL_NAMES)):
            count = per_relation.get(relation, 0)
            relation_edges[REL_NAMES[relation]] += count
            relation_density[REL_NAMES[relation]].append(count / pair_space)

        bucket = size_bins[_size_bin(len(conj_graph) + len(prem_graph))]
        bucket["examples"] += 1
        bucket["construction_ms"].append(elapsed_ms)
        if label == 1:
            bucket["positive"] += 1
            bucket["positive_complement"] += int(has_complement)
        else:
            bucket["negative"] += 1
            bucket["negative_complement"] += int(has_complement)

        if index % 1000 == 0:
            print(
                f"[audit] {index}/{len(examples)} skipped={skipped}", flush=True
            )

    def coverage(label, key):
        group = by_label[label]
        return group[key] / max(1, group["examples"])

    strata = {}
    for name, bucket in size_bins.items():
        times = bucket.pop("construction_ms")
        bucket["positive_complement_coverage"] = (
            bucket["positive_complement"] / max(1, bucket["positive"])
        )
        bucket["negative_complement_coverage"] = (
            bucket["negative_complement"] / max(1, bucket["negative"])
        )
        bucket["construction_ms_mean"] = sum(times) / max(1, len(times))
        bucket["construction_ms_p95"] = _quantile(times, 0.95)
        strata[name] = bucket

    output = {
        "split": args.split,
        "statements_file": args.statements_file,
        "conjecture_statements_file": (
            args.conjecture_statements_file or args.statements_file
        ),
        "standardize_apart": not args.legacy_variable_names,
        "examples_requested": len(examples),
        "examples_used": sum(group["examples"] for group in by_label.values()),
        "skipped": skipped,
        "allow_parse_skips": bool(args.allow_parse_skips),
        "parse_failures": parse_failures[:100],
        "coverage": {
            "positive_complement": coverage(1, "complement"),
            "negative_complement": coverage(0, "complement"),
            "complement_discriminative_gap": (
                coverage(1, "complement") - coverage(0, "complement")
            ),
            "positive_unifiable": coverage(1, "unifiable"),
            "negative_unifiable": coverage(0, "unifiable"),
            "unifiable_discriminative_gap": (
                coverage(1, "unifiable") - coverage(0, "unifiable")
            ),
            "positive_equality_rewrite": coverage(1, "equality"),
            "negative_equality_rewrite": coverage(0, "equality"),
            "equality_rewrite_discriminative_gap": (
                coverage(1, "equality") - coverage(0, "equality")
            ),
        },
        "relation_edges": dict(relation_edges),
        "relation_density": {
            relation: {
                "mean": sum(values) / max(1, len(values)),
                "median": _quantile(values, 0.5),
                "p95": _quantile(values, 0.95),
            }
            for relation, values in relation_density.items()
        },
        "join_compression": {
            "residual_edges_mean": sum(residual_counts) / max(1, len(residual_counts)),
            "implicit_similarity_edges_mean": (
                sum(implicit_similarity_counts) / max(1, len(implicit_similarity_counts))
            ),
            "implicit_similarity_edges_p95": _quantile(
                implicit_similarity_counts, 0.95
            ),
            "memberships_mean": sum(membership_counts) / max(1, len(membership_counts)),
            "similarity_relations": [REL_NAMES[index] for index in SIM_RELATIONS],
        },
        "construction_ms": {
            "mean": sum(construction_ms) / max(1, len(construction_ms)),
            "median": _quantile(construction_ms, 0.5),
            "p95": _quantile(construction_ms, 0.95),
        },
        "complexity_strata": strata,
    }
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)
    print(json.dumps(output["coverage"], indent=2), flush=True)
    print(f"[audit] wrote {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
