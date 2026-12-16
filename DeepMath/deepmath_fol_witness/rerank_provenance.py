"""Provenance contract for resumable LPWL reranking, without ML imports."""

import json
import os.path as osp

from .provenance import sha256_file


def build_rerank_contract(args):
    premise_statements_path = osp.abspath(
        osp.join(args.data_root, args.statements_file)
    )
    conjecture_statements_path = osp.abspath(
        osp.join(args.data_root, args.conjecture_statements_file)
        if args.conjecture_statements_file
        else premise_statements_path
    )
    input_paths = {
        "candidates": osp.abspath(args.candidates_jsonl),
        "checkpoint": osp.abspath(args.checkpoint),
        "premise_statements": premise_statements_path,
        "conjecture_statements": conjecture_statements_path,
        "node_dictionary": osp.abspath(
            osp.join(args.data_root, args.node_dict_file)
        ),
    }
    for name, path in input_paths.items():
        if not osp.isfile(path):
            raise FileNotFoundError(f"reranking input is missing: {name} -> {path}")
    source_dir = osp.dirname(__file__)
    source_paths = {
        name: osp.join(source_dir, name)
        for name in (
            "rerank_candidates.py",
            "rerank_provenance.py",
            "dataset.py",
            "graph.py",
            "model.py",
            "unification_feature.py",
        )
    }
    return {
        "schema_version": 1,
        "stage": "lpwl_fixed_candidate_reranking",
        "input": {
            name: {"path": path, "sha256": sha256_file(path)}
            for name, path in input_paths.items()
        },
        "source_sha256": {
            name: sha256_file(path) for name, path in source_paths.items()
        },
        "model": {
            "witness_backend": args.witness_backend,
            "disabled_relations": sorted(args.disabled_relations),
            "standardize_apart": True,
            "use_literal_pool": not args.no_literal_pool,
            "use_relation_attention": not args.no_relation_attention,
            "hidden": args.hidden,
            "layers": args.layers,
            "type_dim": args.type_dim,
            "n_rules": args.n_rules,
        },
        "execution": {
            "device": args.device,
            "batch_size": args.batch_size,
            "build_chunk": args.build_chunk,
            "tie_break": "score_desc_then_premise_name_asc",
        },
    }


def load_completed_partial(path, contract_hash):
    completed = set()
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"malformed reranking partial at line {line_number}: {error}"
                ) from error
            problem = record.get("problem")
            if not problem:
                raise ValueError(
                    f"reranking partial has no problem at line {line_number}"
                )
            if problem in completed:
                raise ValueError(f"reranking partial repeats problem: {problem}")
            if record.get("rerank_contract_sha256") != contract_hash:
                raise ValueError(
                    "reranking partial contains records from a stale contract"
                )
            completed.add(problem)
    return completed
