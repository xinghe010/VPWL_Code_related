import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import os.path as osp
import platform
import subprocess
from collections import Counter

from .build_fol_vocabulary import TOKENIZER_SPEC as FOL_VOCAB_TOKENIZER_SPEC
from .build_retrieval_candidates import BM25_IMPLEMENTATION, TOKENIZER_SPEC
from .io import load_statements, read_json, read_jsonl, write_json


def _sha256(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _stable_json_sha256(value):
    encoded = json.dumps(
        value,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _environment(eprover_bin):
    packages = {}
    for distribution in (
        "torch",
        "torch-geometric",
        "torch-scatter",
        "lark",
        "numpy",
    ):
        try:
            packages[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            packages[distribution] = None
    cuda = {"available": None, "runtime": None, "cudnn": None, "devices": []}
    try:
        import torch

        cuda = {
            "available": torch.cuda.is_available(),
            "runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "devices": [
                torch.cuda.get_device_name(index)
                for index in range(torch.cuda.device_count())
            ],
        }
    except Exception as error:
        cuda["inspection_error"] = str(error)
    eprover_version = None
    if eprover_bin and osp.isfile(eprover_bin):
        completed = subprocess.run(
            [eprover_bin, "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
        eprover_version = completed.stdout.strip().splitlines()[:3]
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "cuda": cuda,
        "eprover_version": eprover_version,
    }


def _read_examples(data_root, split):
    return read_json(osp.join(data_root, split, "raw", f"{split}.json"))


def _audit_candidates(
    path,
    split_problems,
    chronology_index,
    theorem_by_problem,
    conjecture_by_problem,
    positive_by_problem,
    statements,
):
    errors = []
    if not osp.isfile(path):
        return {
            "path": path,
            "records": 0,
            "pool_size_min": 0,
            "pool_size_max": 0,
            "pool_size_mean": 0.0,
            "candidate_recall_mean": 0.0,
            "errors": [f"candidate file is missing: {path}"],
        }
    records = 0
    pool_sizes = []
    candidate_recalls = []
    seen = set()
    contract_hashes = set()
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            digest.update(raw_line)
            if not raw_line.strip():
                continue
            try:
                record = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                errors.append(
                    f"malformed candidate JSONL at line {line_number}: {error}"
                )
                continue
            contract_hash = record.get("retrieval_contract_sha256")
            if not isinstance(contract_hash, str) or len(contract_hash) != 64:
                errors.append(
                    f"candidate record has no valid retrieval contract: "
                    f"{record.get('problem', line_number)}"
                )
            else:
                contract_hashes.add(contract_hash)
            records += 1
            problem = record.get("problem")
            if not problem:
                errors.append("candidate record has no problem identifier")
                continue
            if problem in seen:
                errors.append(f"duplicate candidate record: {problem}")
            seen.add(problem)
            if problem not in split_problems:
                errors.append(f"candidate problem outside split: {problem}")
                continue
            if record.get("oracle_positive_injection"):
                errors.append(f"oracle-positive injection in main candidates: {problem}")
            if record.get("availability_protocol") != "chronological_prefix":
                errors.append(
                    f"non-chronological candidate protocol: {problem} -> "
                    f"{record.get('availability_protocol')}"
                )
            theorem_name = theorem_by_problem.get(problem, problem)
            theorem_position = chronology_index.get(theorem_name)
            if theorem_position is None:
                errors.append(f"candidate theorem absent from chronology: {problem}")
                continue
            if record.get("conjecture") != conjecture_by_problem.get(problem):
                errors.append(f"candidate conjecture mismatch: {problem}")
            if int(record.get("available_premises", -1)) != theorem_position:
                errors.append(f"incorrect chronological prefix size: {problem}")
            items = record.get("items")
            if not isinstance(items, list) or not items:
                errors.append(f"empty or malformed candidate list: {problem}")
                continue
            pool_sizes.append(len(items))
            names = [item.get("premise") for item in items]
            if any(not name for name in names):
                errors.append(f"candidate item without premise name: {problem}")
                continue
            if len(names) != len(set(names)):
                errors.append(f"duplicate candidate premise: {problem}")
            for item, premise in zip(items, names):
                position = chronology_index.get(premise)
                if position is None or position >= theorem_position:
                    errors.append(
                        f"future or unknown candidate: {problem} <- {premise}"
                    )
                    break
                if premise not in statements:
                    errors.append(f"candidate premise has no FOF statement: {premise}")
                    break
                for score_key in ("retrieval_score", "score"):
                    try:
                        score = float(item[score_key])
                    except (KeyError, TypeError, ValueError):
                        errors.append(
                            f"missing or non-numeric {score_key}: "
                            f"{problem} <- {premise}"
                        )
                        break
                    if not math.isfinite(score):
                        errors.append(
                            f"non-finite {score_key}: {problem} <- {premise}"
                        )
                        break
            positives = positive_by_problem.get(problem, set())
            if int(record.get("positive_count", -1)) != len(positives):
                errors.append(f"incorrect positive_count: {problem}")
            for item in items:
                expected_label = int(item["premise"] in positives)
                if int(item.get("label", -1)) != expected_label:
                    errors.append(
                        f"incorrect candidate label: {problem} <- {item['premise']}"
                    )
                    break
            expected_recall = len(positives & set(names)) / max(1, len(positives))
            candidate_recalls.append(expected_recall)
            if (
                abs(float(record.get("candidate_recall", -1.0)) - expected_recall)
                > 1e-12
            ):
                errors.append(f"incorrect candidate_recall: {problem}")
    if len(contract_hashes) != 1:
        errors.append(
            "candidate records do not share one retrieval provenance contract"
        )
    missing = split_problems - seen
    if missing:
        errors.append(f"candidate file misses {len(missing)} split theorems")
    return {
        "path": path,
        "records": records,
        "pool_size_min": min(pool_sizes, default=0),
        "pool_size_max": max(pool_sizes, default=0),
        "pool_size_mean": sum(pool_sizes) / max(1, len(pool_sizes)),
        "candidate_recall_mean": sum(candidate_recalls)
        / max(1, len(candidate_recalls)),
        "sha256": digest.hexdigest(),
        "retrieval_contract_sha256": (
            next(iter(contract_hashes)) if len(contract_hashes) == 1 else None
        ),
        "errors": errors,
    }


def _audit_candidate_summary(
    path,
    split,
    candidate_audit,
    expected_pool_size=0,
    expected_bm25_k1=1.5,
    expected_bm25_b=0.75,
    expected_input_sha256=None,
    expected_source_sha256="",
):
    errors = []
    if not path:
        return errors
    if not osp.isfile(path):
        return [f"candidate summary is missing: {path}"]
    summary = read_json(path)
    if summary.get("protocol") != "chronological_prefix_no_future_idf":
        errors.append(f"invalid BM25 protocol in {path}")
    if summary.get("oracle_positive_injection") is not False:
        errors.append(f"candidate summary permits positive injection: {path}")
    if summary.get("split") != split:
        errors.append(f"candidate summary split mismatch: {path}")
    if int(summary.get("problems", -1)) != candidate_audit["records"]:
        errors.append(f"candidate summary problem count mismatch: {path}")
    declared_recall = float(summary.get("mean_candidate_recall", -1.0))
    if abs(declared_recall - candidate_audit["candidate_recall_mean"]) > 1e-12:
        errors.append(f"candidate summary recall mismatch: {path}")
    pool_size = int(summary.get("pool_size", -1))
    if expected_pool_size and pool_size != expected_pool_size:
        errors.append(
            f"candidate summary pool size is {pool_size}, expected "
            f"{expected_pool_size}: {path}"
        )
    if candidate_audit["pool_size_max"] > pool_size:
        errors.append(f"candidate list exceeds declared pool size: {path}")
    if summary.get("chronology_file") != "chronology_seq":
        errors.append(f"candidate summary uses unexpected chronology: {path}")
    if summary.get("statements_file") != "statements_all":
        errors.append(f"candidate summary uses unexpected statements: {path}")
    contract = summary.get("retrieval_contract")
    contract_hash = summary.get("retrieval_contract_sha256")
    if not isinstance(contract, dict):
        errors.append(f"candidate summary has no retrieval contract: {path}")
        return errors
    if contract_hash != _stable_json_sha256(contract):
        errors.append(f"candidate retrieval contract hash is invalid: {path}")
    if contract_hash != candidate_audit.get("retrieval_contract_sha256"):
        errors.append(f"candidate records and summary use different contracts: {path}")
    if summary.get("candidate_sha256") != candidate_audit.get("sha256"):
        errors.append(f"candidate file hash differs from its summary: {path}")
    if contract.get("implementation") != BM25_IMPLEMENTATION:
        errors.append(f"candidate summary uses an unknown BM25 implementation: {path}")
    if contract.get("split") != split:
        errors.append(f"candidate retrieval contract split mismatch: {path}")
    if int(contract.get("pool_size", -1)) != pool_size:
        errors.append(f"candidate retrieval contract pool size mismatch: {path}")
    bm25 = contract.get("bm25", {})
    if abs(float(bm25.get("k1", -1.0)) - expected_bm25_k1) > 1e-12:
        errors.append(f"candidate BM25 k1 differs from the declared protocol: {path}")
    if abs(float(bm25.get("b", -1.0)) - expected_bm25_b) > 1e-12:
        errors.append(f"candidate BM25 b differs from the declared protocol: {path}")
    if summary.get("tokenizer") != TOKENIZER_SPEC or contract.get(
        "tokenizer"
    ) != TOKENIZER_SPEC:
        errors.append(f"candidate tokenizer provenance is unexpected: {path}")
    if expected_input_sha256 is not None and contract.get(
        "input_sha256"
    ) != expected_input_sha256:
        errors.append(f"candidate retrieval inputs are stale: {path}")
    if expected_source_sha256 and contract.get(
        "source_sha256"
    ) != expected_source_sha256:
        errors.append(f"candidate retrieval source is stale: {path}")
    return errors


def main():
    parser = argparse.ArgumentParser(
        description="Fail-fast audit of the DeepMath AAAI experiment protocol."
    )
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--project_root", default="")
    parser.add_argument("--test_candidates", default="")
    parser.add_argument("--valid_candidates", default="")
    parser.add_argument("--test_candidate_summary", default="")
    parser.add_argument("--valid_candidate_summary", default="")
    parser.add_argument("--require_clausal", action="store_true")
    parser.add_argument("--require_full_clausal", action="store_true")
    parser.add_argument("--require_fol_vocabulary", action="store_true")
    parser.add_argument("--expected_pool_size", type=int, default=0)
    parser.add_argument("--expected_bm25_k1", type=float, default=1.5)
    parser.add_argument("--expected_bm25_b", type=float, default=0.75)
    parser.add_argument("--eprover_bin", default="")
    parser.add_argument("--output_json", required=True)
    args = parser.parse_args()

    errors = []
    warnings = []
    split_manifest = read_json(
        osp.join(args.data_root, "metadata", "split_manifest.json")
    )
    split_sets = {
        split: set(split_manifest[split])
        for split in ("train", "valid", "test")
    }
    for left, right in (("train", "valid"), ("train", "test"), ("valid", "test")):
        overlap = split_sets[left] & split_sets[right]
        if overlap:
            errors.append(f"{left}/{right} theorem overlap: {len(overlap)}")

    split_stats = {}
    pair_sets = {}
    for split in ("train", "valid", "test"):
        examples = _read_examples(args.data_root, split)
        pairs = {(row["conj_name"], row["prem_name"]) for row in examples}
        pair_sets[split] = pairs
        labels = Counter(int(row["label"]) for row in examples)
        weights = Counter(float(row.get("pair_weight", 1.0)) for row in examples)
        example_problems = {row["problem"] for row in examples}
        if example_problems != split_sets[split]:
            errors.append(
                f"{split} raw examples and split manifest cover different theorems"
            )
        if len(pairs) != len(examples):
            errors.append(f"{split} contains duplicate conjecture-premise pairs")
        if split == "train" and set(weights) != {1.0}:
            errors.append(
                f"training pair weights are not uniformly 1.0: {dict(weights)}"
            )
        split_stats[split] = {
            "theorems": len(example_problems),
            "pairs": len(examples),
            "positive": labels.get(1, 0),
            "negative": labels.get(0, 0),
            "positive_rate": labels.get(1, 0) / max(1, len(examples)),
            "pair_weights": dict(weights),
        }
    for left, right in (("train", "valid"), ("train", "test"), ("valid", "test")):
        overlap = pair_sets[left] & pair_sets[right]
        if overlap:
            errors.append(f"{left}/{right} pair overlap: {len(overlap)}")

    prepare_summary = read_json(
        osp.join(args.data_root, "metadata", "prepare_summary.json")
    )
    protocol = prepare_summary.get("binary_protocol", {})
    if protocol.get("split_unit") != "theorem":
        errors.append("prepared data is not split at theorem level")
    if protocol.get("theorem_disjoint") is not True:
        errors.append("prepared data does not declare theorem-disjoint splits")
    if protocol.get("positive_weight") != 1.0:
        errors.append("prepared data does not declare positive_weight=1.0")
    if protocol.get("training_negative_policy") != "all_official_hard_negatives":
        errors.append("training did not retain all official hard negatives")
    if protocol.get("checkpoint_selection") != "validation_accuracy":
        errors.append("checkpoint selection is not validation accuracy")
    if protocol.get("test_access") != "once_after_checkpoint_selection":
        errors.append("test-access contract is not single final evaluation")
    if prepare_summary.get("num_problems") != 32524:
        warnings.append(
            "parsed problem count differs from the official 32,524; report the "
            "actual rejection audit and do not claim the full corpus silently"
        )

    chronology_path = osp.join(args.data_root, "chronology_seq")
    with open(chronology_path, "r", encoding="utf-8") as handle:
        chronology = [line.strip() for line in handle if line.strip()]
    chronology_index = {name: index for index, name in enumerate(chronology)}
    if len(chronology_index) != len(chronology):
        errors.append("chronology_seq contains duplicate names")
    statements = load_statements(osp.join(args.data_root, "statements_all"))
    if set(chronology) - set(statements):
        errors.append("chronology contains names absent from statements_all")

    problem_records = read_jsonl(
        osp.join(args.data_root, "metadata", "problems.jsonl")
    )
    if len({record["problem"] for record in problem_records}) != len(problem_records):
        errors.append("metadata/problems.jsonl contains duplicate problem IDs")
    theorem_by_problem = {
        record["problem"]: record.get("theorem_name", record["problem"])
        for record in problem_records
    }
    conjecture_by_problem = {
        record["problem"]: record["conjecture"] for record in problem_records
    }
    positive_by_problem = {
        record["problem"]: set(record["positive_premises"])
        for record in problem_records
    }
    metadata_problems = set(theorem_by_problem)
    if metadata_problems != set().union(*split_sets.values()):
        errors.append("problem metadata and split manifest cover different theorems")
    for problem, theorem in theorem_by_problem.items():
        theorem_position = chronology_index.get(theorem)
        if theorem_position is None:
            errors.append(f"theorem absent from chronology: {problem} -> {theorem}")
            continue
        conjecture = conjecture_by_problem[problem]
        if conjecture not in statements:
            errors.append(f"conjecture absent from statements_all: {problem}")
        invalid_positive = next(
            (
                premise
                for premise in positive_by_problem[problem]
                if premise not in chronology_index
                or chronology_index[premise] >= theorem_position
            ),
            None,
        )
        if invalid_positive is not None:
            errors.append(
                f"non-prior positive premise: {problem} <- {invalid_positive}"
            )
    candidate_audits = {}
    expected_retrieval_inputs = {
        "statements": _sha256(osp.join(args.data_root, "statements_all")),
        "problem_metadata": _sha256(
            osp.join(args.data_root, "metadata", "problems.jsonl")
        ),
        "split_manifest": _sha256(
            osp.join(args.data_root, "metadata", "split_manifest.json")
        ),
        "chronology": _sha256(osp.join(args.data_root, "chronology_seq")),
    }
    retrieval_source_sha256 = ""
    if args.project_root:
        retrieval_source_path = osp.join(
            args.project_root,
            "deepmath_fol_witness",
            "build_retrieval_candidates.py",
        )
        if osp.isfile(retrieval_source_path):
            retrieval_source_sha256 = _sha256(retrieval_source_path)
    for split, path, summary_path in (
        ("valid", args.valid_candidates, args.valid_candidate_summary),
        ("test", args.test_candidates, args.test_candidate_summary),
    ):
        if path:
            audit = _audit_candidates(
                path,
                split_sets[split],
                chronology_index,
                theorem_by_problem,
                conjecture_by_problem,
                positive_by_problem,
                statements,
            )
            candidate_audits[split] = audit
            errors.extend(audit["errors"])
            errors.extend(
                _audit_candidate_summary(
                    summary_path,
                    split,
                    audit,
                    expected_pool_size=args.expected_pool_size,
                    expected_bm25_k1=args.expected_bm25_k1,
                    expected_bm25_b=args.expected_bm25_b,
                    expected_input_sha256=expected_retrieval_inputs,
                    expected_source_sha256=retrieval_source_sha256,
                )
            )

    if args.require_fol_vocabulary:
        vocabulary_manifest_path = osp.join(
            args.data_root, "metadata", "fol_vocabulary_manifest.json"
        )
        vocabulary_path = osp.join(args.data_root, "node_dict_fol.pkl")
        base_vocabulary_path = osp.join(args.data_root, "node_dict.pkl")
        if not osp.isfile(vocabulary_manifest_path):
            errors.append("required FOL vocabulary manifest is missing")
        elif not osp.isfile(vocabulary_path):
            errors.append("required node_dict_fol.pkl is missing")
        else:
            vocabulary_manifest = read_json(vocabulary_manifest_path)
            vocabulary_contract = vocabulary_manifest.get("contract")
            if vocabulary_manifest.get("protocol") != "direct_fol_vocabulary_v1":
                errors.append("FOL vocabulary protocol is unexpected")
            if not isinstance(vocabulary_contract, dict):
                errors.append("FOL vocabulary contract is missing")
            elif vocabulary_manifest.get(
                "contract_sha256"
            ) != _stable_json_sha256(vocabulary_contract):
                errors.append("FOL vocabulary contract hash is invalid")
            else:
                statements_all_path = osp.join(args.data_root, "statements_all")
                if not osp.isfile(base_vocabulary_path):
                    errors.append("base node_dict.pkl is missing for FOL vocabulary")
                elif not osp.isfile(statements_all_path):
                    errors.append("statements_all is missing for FOL vocabulary")
                else:
                    expected_vocabulary_inputs = {
                        "base_node_dict": _sha256(base_vocabulary_path),
                        "statements": _sha256(statements_all_path),
                    }
                    if vocabulary_contract.get(
                        "input_sha256"
                    ) != expected_vocabulary_inputs:
                        errors.append("FOL vocabulary input hashes are stale")
                if vocabulary_contract.get(
                    "tokenizer"
                ) != FOL_VOCAB_TOKENIZER_SPEC:
                    errors.append("FOL vocabulary tokenizer is unexpected")
                if args.project_root:
                    vocabulary_source = osp.join(
                        args.project_root,
                        "deepmath_fol_witness",
                        "build_fol_vocabulary.py",
                    )
                    if (
                        not osp.isfile(vocabulary_source)
                        or vocabulary_contract.get("source_sha256")
                        != _sha256(vocabulary_source)
                    ):
                        errors.append("FOL vocabulary source hash is stale")
            if vocabulary_manifest.get("output_sha256") != _sha256(
                vocabulary_path
            ):
                errors.append("FOL vocabulary output hash is stale")
            if vocabulary_manifest.get("base_ids_preserved") is not True:
                errors.append("FOL vocabulary does not preserve base token IDs")
            if int(vocabulary_manifest.get("statement_count", -1)) != len(
                statements
            ):
                errors.append("FOL vocabulary statement count is stale")

    if args.require_clausal or args.require_full_clausal:
        manifest_path = osp.join(args.data_root, "clause_lifting_manifest.json")
        if not osp.isfile(manifest_path):
            errors.append("required clause_lifting_manifest.json is missing")
        else:
            clause_manifest = read_json(manifest_path)
            if clause_manifest.get("failures"):
                errors.append("clause lifting manifest contains failed jobs")
            if clause_manifest.get("converted_jobs") != clause_manifest.get("jobs"):
                errors.append("clause lifting did not convert every required job")
            if clause_manifest.get("command_contract") != [
                "--cnf",
                "--free-numbers",
                "--tstp-format",
            ]:
                errors.append("clause lifting used an unexpected ATP command")
            if clause_manifest.get("deterministic_output_order") is not True:
                errors.append("clause lifting does not certify deterministic output")
            if clause_manifest.get("resumable_conversion_cache") is not True:
                errors.append("clause lifting does not certify resumable conversion")
            resume_contract = clause_manifest.get("resume_contract")
            resume_contract_sha256 = clause_manifest.get(
                "resume_contract_sha256"
            )
            if not isinstance(resume_contract, dict):
                errors.append("clause lifting is missing its resume contract")
            elif resume_contract_sha256 != _stable_json_sha256(resume_contract):
                errors.append("clause-lifting resume contract hash is invalid")
            else:
                if resume_contract.get("schema_version") != 1:
                    errors.append(
                        "clause-lifting resume contract schema is unsupported"
                    )
                if resume_contract.get("input_sha256") != clause_manifest.get(
                    "input_sha256"
                ):
                    errors.append(
                        "clause-lifting resume contract input hashes disagree"
                    )
                if resume_contract.get("command_contract") != clause_manifest.get(
                    "command_contract"
                ):
                    errors.append(
                        "clause-lifting resume contract command disagrees"
                    )
                if int(resume_contract.get("job_count", -1)) != int(
                    clause_manifest.get("jobs", -2)
                ):
                    errors.append(
                        "clause-lifting resume contract job count disagrees"
                    )
                if bool(
                    resume_contract.get("all_input_statements_as_premises")
                ) != bool(
                    clause_manifest.get("all_input_statements_as_premises")
                ):
                    errors.append(
                        "clause-lifting resume contract mode disagrees"
                    )
                if args.project_root:
                    clausifier_source = osp.join(
                        args.project_root,
                        "deepmath_fol_witness",
                        "clausify_deepmath.py",
                    )
                    if (
                        not osp.isfile(clausifier_source)
                        or resume_contract.get("clausifier_source_sha256")
                        != _sha256(clausifier_source)
                    ):
                        errors.append(
                            "clause-lifting resume contract source hash is stale"
                        )
            if args.require_full_clausal and not clause_manifest.get(
                "all_input_statements_as_premises"
            ):
                errors.append(
                    "full retrieval requires all input statements to be clausified"
                )
            if args.require_full_clausal and int(
                clause_manifest.get("premises", -1)
            ) != len(statements):
                errors.append(
                    "full clausal premise count differs from statements_all"
                )
            input_hashes = clause_manifest.get("input_sha256", {})
            input_paths = {
                "statements": clause_manifest.get("input_statements", ""),
                "problem_metadata": osp.join(
                    args.data_root, "metadata", "problems.jsonl"
                ),
                "node_dict": osp.join(args.data_root, "node_dict.pkl"),
            }
            for key, path in input_paths.items():
                if not path or not osp.isfile(path):
                    errors.append(f"clause-lifting input is missing: {key}")
                elif input_hashes.get(key) != _sha256(path):
                    errors.append(f"clause-lifting input hash mismatch: {key}")
            if args.eprover_bin:
                if not osp.isfile(args.eprover_bin):
                    errors.append("declared E Prover binary is missing")
                elif input_hashes.get("eprover") != _sha256(args.eprover_bin):
                    errors.append("clause lifting used a different E Prover binary")
        for relative in (
            "statements_all_clausal",
            "statements_all_clausal_negated",
            "node_dict_clausal.pkl",
        ):
            path = osp.join(args.data_root, relative)
            if not osp.isfile(path) or osp.getsize(path) == 0:
                errors.append(f"required clausal artifact is missing or empty: {relative}")
        if osp.isfile(manifest_path):
            output_hashes = read_json(manifest_path).get("output_sha256", {})
            for key, relative in (
                ("statements", "statements_all_clausal"),
                ("conjecture_statements", "statements_all_clausal_negated"),
                ("node_dict", "node_dict_clausal.pkl"),
            ):
                path = osp.join(args.data_root, relative)
                if osp.isfile(path) and output_hashes.get(key) != _sha256(path):
                    errors.append(f"clause-lifting output hash mismatch: {relative}")

    hashes = {}
    for relative in (
        "metadata/split_manifest.json",
        "metadata/prepare_summary.json",
        "metadata/chronology_manifest.json",
        "metadata/fol_vocabulary_manifest.json",
        "chronology_seq",
        "statements_all",
        "node_dict.pkl",
        "node_dict_fol.pkl",
    ):
        path = osp.join(args.data_root, relative)
        if osp.isfile(path):
            hashes[relative] = _sha256(path)
        elif relative in {
            "metadata/fol_vocabulary_manifest.json",
            "node_dict_fol.pkl",
        } and not args.require_fol_vocabulary:
            continue
        else:
            errors.append(f"required protocol file is missing: {relative}")
    if args.project_root:
        for relative in (
            "deepmath_fol_witness/model.py",
            "deepmath_fol_witness/unification_feature.py",
            "deepmath_fol_witness/graph.py",
            "deepmath_fol_witness/dataset.py",
            "deepmath_fol_witness/method_contract.py",
            "deepmath_fol_witness/main.py",
            "deepmath_fol_witness/trainer.py",
            "deepmath_fol_witness/rerank_candidates.py",
            "deepmath_fol_witness/prepare_deepmath.py",
            "deepmath_fol_witness/prepare_chronology.py",
            "deepmath_fol_witness/build_fol_vocabulary.py",
            "deepmath_fol_witness/build_retrieval_candidates.py",
            "deepmath_fol_witness/statistics_utils.py",
            "deepmath_fol_witness/provenance.py",
            "deepmath_fol_witness/rerank_provenance.py",
            "deepmath_fol_witness/protocol_audit.py",
            "deepmath_fol_witness/evaluate_eprover_stream.py",
            "deepmath_fol_witness/evaluate_eprover_deepmath.py",
            "deepmath_fol_witness/compare_eprover.py",
            "deepmath_fol_witness/holm_correction.py",
            "deepmath_fol_witness/build_aaai_tables.py",
            "deepmath_fol_witness/charcnn_baseline.py",
            "deepmath_fol_witness/aggregate_runs.py",
            "deepmath_fol_witness/ensemble_predictions.py",
            "deepmath_fol_witness/compare_predictions.py",
            "deepmath_fol_witness/metrics_rankings_stream.py",
            "deepmath_fol_witness/compare_rankings_stream.py",
            "deepmath_fol_witness/tune_fusion.py",
            "deepmath_fol_witness/fuse_rankings.py",
            "run_all_experiments.sh",
            "scripts/train_variant.sh",
            "scripts/rerank_variant.sh",
        ):
            path = osp.join(args.project_root, relative)
            if osp.isfile(path):
                hashes[f"source:{relative}"] = _sha256(path)
            else:
                errors.append(f"required source file is missing: {relative}")

    output = {
        "status": "PASS" if not errors else "FAIL",
        "protocol": "deepmath_aaai_direct_fol_and_chronological_retrieval_v2",
        "input_representation": "original_first_order_logic",
        "environment": _environment(args.eprover_bin),
        "split_stats": split_stats,
        "candidate_audits": candidate_audits,
        "hashes_sha256": hashes,
        "warnings": warnings,
        "errors": errors,
    }
    write_json(output, args.output_json)
    print(json.dumps(output, indent=2))
    if errors:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
