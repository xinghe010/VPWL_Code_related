import argparse
import bisect
import json
import math
import os
import os.path as osp
import re
from collections import Counter, defaultdict

from .io import load_statements, read_json, read_jsonl
from .provenance import sha256_file, stable_json_sha256, write_json_atomic


TOKEN_RE = re.compile(r"[A-Za-z_$][A-Za-z0-9_]*")
STOP_TOKENS = {"fof", "axiom", "conjecture", "negated_conjecture"}
BM25_IMPLEMENTATION = "okapi_bm25_robertson_idf_v1"
TOKENIZER_SPEC = {
    "name": "tptp_symbol_tokenizer_v1",
    "regex": TOKEN_RE.pattern,
    "case_sensitive": True,
    "stop_tokens": sorted(STOP_TOKENS),
    "strip_statement_name_and_role": True,
    "normalize_variables": False,
}


def _formula_payload(text):
    text = text.strip()
    if text.lower().startswith(("fof(", "cnf(")):
        first = text.find(",")
        second = text.find(",", first + 1)
        if first >= 0 and second >= 0:
            payload = text[second + 1 :].strip()
            if payload.endswith("."):
                payload = payload[:-1].rstrip()
            if payload.endswith(")"):
                payload = payload[:-1].rstrip()
            return payload
    return text


def _tokens(text):
    return [
        token
        for token in TOKEN_RE.findall(_formula_payload(text))
        if token not in STOP_TOKENS
    ]


def _load_availability(path):
    if not path:
        return None
    return {
        row["problem"]: list(row["premises"])
        for row in read_jsonl(path)
    }


def _load_chronology(path):
    if not path:
        return None
    with open(path, "r", encoding="utf-8") as handle:
        names = [line.strip() for line in handle if line.strip()]
    if len(names) != len(set(names)):
        raise ValueError(f"chronology contains duplicate statement names: {path}")
    return names


def _build_retrieval_contract(
    *,
    split,
    pool_size,
    k1,
    b,
    availability_protocol,
    statements_path,
    chronology_path,
    availability_path,
    problems_path,
    split_manifest_path,
    source_path=__file__,
):
    input_paths = {
        "statements": statements_path,
        "problem_metadata": problems_path,
        "split_manifest": split_manifest_path,
    }
    if chronology_path:
        input_paths["chronology"] = chronology_path
    if availability_path:
        input_paths["availability"] = availability_path
    return {
        "schema_version": 1,
        "stage": "chronological_bm25_candidate_generation",
        "implementation": BM25_IMPLEMENTATION,
        "split": split,
        "pool_size": int(pool_size),
        "availability_protocol": availability_protocol,
        "bm25": {
            "k1": float(k1),
            "b": float(b),
            "idf": "log(1+(N-df+0.5)/(df+0.5))",
            "query_term_frequency": "linear_multiplicity",
        },
        "tokenizer": TOKENIZER_SPEC,
        "tie_break": "score_desc_then_premise_name_asc",
        "zero_score_backfill": "chronology_order",
        "input_sha256": {
            name: sha256_file(path) for name, path in input_paths.items()
        },
        "source_sha256": sha256_file(source_path),
    }


def _can_reuse_candidates(
    output_candidates,
    output_summary,
    contract,
    *,
    write_oracle=False,
    output_oracle="",
):
    if not osp.isfile(output_candidates) or not osp.isfile(output_summary):
        return False
    try:
        summary = read_json(output_summary)
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    contract_hash = stable_json_sha256(contract)
    if summary.get("retrieval_contract") != contract:
        return False
    if summary.get("retrieval_contract_sha256") != contract_hash:
        return False
    if summary.get("candidate_sha256") != sha256_file(output_candidates):
        return False
    if write_oracle:
        if not output_oracle or not osp.isfile(output_oracle):
            return False
        if summary.get("oracle_candidate_sha256") != sha256_file(output_oracle):
            return False
    return True


def _build_index(statements, premise_bank):
    postings = defaultdict(list)
    lengths = []
    for document_id, premise in enumerate(premise_bank):
        counts = Counter(_tokens(statements[premise]))
        lengths.append(sum(counts.values()))
        for token, frequency in counts.items():
            postings[token].append((document_id, frequency))
    prefix_lengths = [0]
    for length in lengths:
        prefix_lengths.append(prefix_lengths[-1] + length)
    return postings, lengths, prefix_lengths


def _rank(
    query,
    premise_bank,
    postings,
    lengths,
    pool_size,
    *,
    excluded,
    allowed_names=None,
    max_document_id=None,
    prefix_lengths=None,
    k1=1.5,
    b=0.75,
):
    allowed = None if allowed_names is None else set(allowed_names)
    query_terms = Counter(_tokens(query))
    num_documents = (
        len(premise_bank)
        if max_document_id is None
        else int(max_document_id)
    )
    if not 0 <= num_documents <= len(premise_bank):
        raise ValueError("max_document_id is outside the premise bank")
    if prefix_lengths is None:
        total_length = sum(lengths[:num_documents])
    else:
        total_length = prefix_lengths[num_documents]
    average_length = total_length / max(1, num_documents)
    scores = defaultdict(float)
    for token, query_frequency in query_terms.items():
        token_postings = postings.get(token, ())
        posting_limit = (
            len(token_postings)
            if max_document_id is None
            else bisect.bisect_left(token_postings, (num_documents, -1))
        )
        available_postings = token_postings[:posting_limit]
        document_frequency = len(available_postings)
        if not document_frequency:
            continue
        inverse_frequency = math.log(
            1.0
            + (num_documents - document_frequency + 0.5)
            / (document_frequency + 0.5)
        )
        for document_id, term_frequency in available_postings:
            premise = premise_bank[document_id]
            if premise == excluded or (allowed is not None and premise not in allowed):
                continue
            denominator = term_frequency + k1 * (
                1.0 - b + b * lengths[document_id] / max(1e-12, average_length)
            )
            scores[document_id] += (
                query_frequency
                * inverse_frequency
                * term_frequency
                * (k1 + 1.0)
                / max(1e-12, denominator)
            )

    ranked_ids = sorted(
        scores,
        key=lambda document_id: (
            -scores[document_id], premise_bank[document_id]
        ),
    )
    selected = ranked_ids[:pool_size]
    selected_set = set(selected)
    if len(selected) < pool_size:
        for document_id, premise in enumerate(premise_bank[:num_documents]):
            if document_id in selected_set or premise == excluded:
                continue
            if allowed is not None and premise not in allowed:
                continue
            selected.append(document_id)
            selected_set.add(document_id)
            if len(selected) == pool_size:
                break
    return [
        (premise_bank[document_id], float(scores.get(document_id, 0.0)))
        for document_id in selected
    ]


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Build BM25 first-stage DeepMath candidate pools for end-to-end "
            "retrieval and oracle-positive controlled reranking."
        )
    )
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--pool_size", type=int, default=2048)
    parser.add_argument("--bm25_k1", type=float, default=1.5)
    parser.add_argument("--bm25_b", type=float, default=0.75)
    parser.add_argument(
        "--statements_file",
        default="statements_all",
        help="Full Mizar40 statement corpus copied into data_root.",
    )
    parser.add_argument(
        "--chronology_file",
        default="chronology_seq",
        help="One statement name per line in Mizar40 chronological order.",
    )
    parser.add_argument("--availability_file", default="")
    parser.add_argument(
        "--allow_global_pool",
        action="store_true",
        help="Diagnostic only: permit a non-chronological global observed pool.",
    )
    parser.add_argument(
        "--write_oracle",
        action="store_true",
        help="Write an explicitly marked positive-injected ceiling file.",
    )
    parser.add_argument("--output_candidates", default="")
    parser.add_argument("--output_oracle_candidates", default="")
    parser.add_argument("--output_summary", default="")
    parser.add_argument(
        "--reuse_if_valid",
        action="store_true",
        help="Reuse outputs only when their complete provenance contract matches.",
    )
    args = parser.parse_args()
    if args.pool_size < 1024:
        raise ValueError("pool_size must be at least 1024 for Top-1024 evaluation")
    if args.bm25_k1 <= 0:
        raise ValueError("bm25_k1 must be positive")
    if not 0.0 <= args.bm25_b <= 1.0:
        raise ValueError("bm25_b must be between 0 and 1")

    statements_path = osp.join(args.data_root, args.statements_file)
    chronology_path = osp.join(args.data_root, args.chronology_file)
    problems_path = osp.join(args.data_root, "metadata", "problems.jsonl")
    split_manifest_path = osp.join(
        args.data_root, "metadata", "split_manifest.json"
    )
    statements = load_statements(statements_path)
    records = read_jsonl(problems_path)
    split_manifest = read_json(split_manifest_path)
    selected_problems = set(split_manifest[args.split])
    selected_records = [
        record for record in records if record["problem"] in selected_problems
    ]
    chronology = _load_chronology(
        chronology_path if osp.isfile(chronology_path) else ""
    )
    availability = _load_availability(args.availability_file)
    if chronology is not None and availability is not None:
        raise ValueError("use chronology_file or availability_file, not both")
    if chronology is None and availability is None and not args.allow_global_pool:
        raise ValueError(
            "chronological availability is required. Run prepare_chronology "
            "or pass --allow_global_pool for a diagnostic-only result."
        )
    chronology_index = None
    if chronology is not None:
        missing_statements = [name for name in chronology if name not in statements]
        if missing_statements:
            raise ValueError(
                f"{len(missing_statements)} chronology entries are absent from "
                f"{statements_path}; first={missing_statements[:3]}"
            )
        premise_bank = chronology
        chronology_index = {name: index for index, name in enumerate(chronology)}
    else:
        premise_bank = sorted({
            premise for record in records for premise in record["premises"]
        })
    if availability is not None:
        missing = selected_problems - availability.keys()
        if missing:
            raise ValueError(
                f"availability file misses {len(missing)} split problems"
            )

    availability_protocol = (
        "chronological_prefix"
        if chronology_index is not None
        else (
            "supplied_availability"
            if availability is not None
            else "global_observed_pool_diagnostic"
        )
    )
    output_candidates = args.output_candidates or osp.join(
        args.data_root, "metadata", f"{args.split}_retrieval_candidates.jsonl"
    )
    output_oracle = args.output_oracle_candidates or osp.join(
        args.data_root,
        "metadata",
        f"{args.split}_oracle_rerank_candidates.jsonl",
    )
    output_summary = args.output_summary or osp.join(
        args.data_root, "metadata", f"{args.split}_retrieval_summary.json"
    )
    contract = _build_retrieval_contract(
        split=args.split,
        pool_size=args.pool_size,
        k1=args.bm25_k1,
        b=args.bm25_b,
        availability_protocol=availability_protocol,
        statements_path=statements_path,
        chronology_path=chronology_path if chronology_index is not None else "",
        availability_path=args.availability_file,
        problems_path=problems_path,
        split_manifest_path=split_manifest_path,
    )
    contract_hash = stable_json_sha256(contract)
    if args.reuse_if_valid and _can_reuse_candidates(
        output_candidates,
        output_summary,
        contract,
        write_oracle=args.write_oracle,
        output_oracle=output_oracle,
    ):
        print(
            f"[retrieval-reuse] verified contract={contract_hash} "
            f"output={output_candidates}",
            flush=True,
        )
        print(json.dumps(read_json(output_summary), indent=2))
        return

    print(
        f"[retrieval-index] statements={len(statements)} "
        f"premise_bank={len(premise_bank)} problems={len(selected_records)}",
        flush=True,
    )
    postings, lengths, prefix_lengths = _build_index(statements, premise_bank)
    os.makedirs(osp.dirname(output_candidates) or ".", exist_ok=True)
    if args.write_oracle:
        os.makedirs(osp.dirname(output_oracle) or ".", exist_ok=True)
    candidate_partial = output_candidates + ".partial"
    oracle_partial = output_oracle + ".partial"
    recalls = []
    oracle_handle = (
        open(oracle_partial, "w", encoding="utf-8")
        if args.write_oracle
        else None
    )
    with open(candidate_partial, "w", encoding="utf-8") as standard_handle:
        for index, record in enumerate(selected_records, start=1):
            positives = set(record["positive_premises"])
            max_document_id = None
            allowed_names = None
            if chronology_index is not None:
                theorem_name = record.get("theorem_name", record["problem"])
                if theorem_name not in chronology_index:
                    raise ValueError(
                        f"test theorem is absent from chronology: {theorem_name}"
                    )
                max_document_id = chronology_index[theorem_name]
                future_positives = [
                    premise
                    for premise in positives
                    if premise not in chronology_index
                    or chronology_index[premise] >= max_document_id
                ]
                if future_positives:
                    raise ValueError(
                        f"{record['problem']} has non-prior proof premises: "
                        f"{future_positives[:3]}"
                    )
            elif availability is not None:
                allowed_names = availability[record["problem"]]
            ranked = _rank(
                statements[record["conjecture"]],
                premise_bank,
                postings,
                lengths,
                args.pool_size,
                excluded=record["conjecture"],
                allowed_names=allowed_names,
                max_document_id=max_document_id,
                prefix_lengths=prefix_lengths,
                k1=args.bm25_k1,
                b=args.bm25_b,
            )
            retrieved_names = {premise for premise, _ in ranked}
            recall = len(positives & retrieved_names) / max(1, len(positives))
            recalls.append(recall)
            items = [
                {
                    "premise": premise,
                    "retrieval_score": score,
                    "score": score,
                    "label": int(premise in positives),
                }
                for premise, score in ranked
            ]
            payload = {
                "problem": record["problem"],
                "conjecture": record["conjecture"],
                "positive_count": len(positives),
                "candidate_recall": recall,
                "oracle_positive_injection": False,
                "availability_protocol": availability_protocol,
                "retrieval_contract_sha256": contract_hash,
                "available_premises": (
                    max_document_id
                    if max_document_id is not None
                    else (
                        len(allowed_names)
                        if allowed_names is not None
                        else len(premise_bank)
                    )
                ),
                "items": items,
            }
            standard_handle.write(json.dumps(payload) + "\n")

            if oracle_handle is not None:
                score_map = dict(ranked)
                oracle_names = list(retrieved_names | positives)
                oracle_names.sort(
                    key=lambda name: (-score_map.get(name, 0.0), name)
                )
                oracle_payload = {
                    **payload,
                    "candidate_recall": 1.0,
                    "oracle_positive_injection": True,
                    "items": [
                        {
                            "premise": premise,
                            "retrieval_score": float(score_map.get(premise, 0.0)),
                            "score": float(score_map.get(premise, 0.0)),
                            "label": int(premise in positives),
                        }
                        for premise in oracle_names
                    ],
                }
                oracle_handle.write(json.dumps(oracle_payload) + "\n")
            if index % 100 == 0 or index == len(selected_records):
                print(
                    f"[retrieval] {index}/{len(selected_records)} "
                    f"mean_candidate_recall={sum(recalls)/len(recalls):.4f}",
                    flush=True,
                )

    if oracle_handle is not None:
        oracle_handle.close()
    os.replace(candidate_partial, output_candidates)
    if args.write_oracle:
        os.replace(oracle_partial, output_oracle)
    summary = {
        "protocol": (
            "chronological_prefix_no_future_idf"
            if chronology_index is not None
            else (
                "supplied_availability"
                if availability is not None
                else "global_observed_premise_bank_diagnostic_only"
            )
        ),
        "oracle_positive_injection": False,
        "split": args.split,
        "problems": len(selected_records),
        "premise_bank": len(premise_bank),
        "pool_size": args.pool_size,
        "bm25_k1": args.bm25_k1,
        "bm25_b": args.bm25_b,
        "tokenizer": TOKENIZER_SPEC,
        "mean_candidate_recall": sum(recalls) / max(1, len(recalls)),
        "full_positive_coverage_rate": sum(
            int(recall == 1.0) for recall in recalls
        ) / max(1, len(recalls)),
        "availability_file": args.availability_file or None,
        "chronology_file": (
            args.chronology_file if chronology_index is not None else None
        ),
        "statements_file": args.statements_file,
        "candidate_file": output_candidates,
        "candidate_sha256": sha256_file(output_candidates),
        "oracle_candidate_file": output_oracle if args.write_oracle else None,
        "oracle_candidate_sha256": (
            sha256_file(output_oracle) if args.write_oracle else None
        ),
        "retrieval_contract": contract,
        "retrieval_contract_sha256": contract_hash,
    }
    write_json_atomic(summary, output_summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
