import argparse
import concurrent.futures
import hashlib
import json
import os
import os.path as osp
import pickle
import re
import shutil
import subprocess
import tempfile
import time

from .formula_parser import fof_formula_transformer
from .graph import Graph
from .utils import Statements, load_pickle


VARIABLE_RE = re.compile(r"\b[A-Z][A-Za-z0-9_]*\b")
CLAUSIFIER_COMMAND_CONTRACT = ("--cnf", "--free-numbers", "--tstp-format")
RESUME_CACHE_SCHEMA_VERSION = 1


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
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


def _jobs_sha256(jobs):
    digest = hashlib.sha256()
    for index, (name, statement, variant) in enumerate(jobs):
        encoded = json.dumps(
            [index, name, variant, statement],
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, byteorder="big"))
        digest.update(encoded)
    return digest.hexdigest()


def _build_resume_contract(
    jobs,
    input_sha256,
    all_input_statements_as_premises,
    max_problems,
    source_path=None,
):
    source_path = osp.realpath(source_path or __file__)
    payload = {
        "schema_version": RESUME_CACHE_SCHEMA_VERSION,
        "input_sha256": dict(input_sha256),
        "jobs_sha256": _jobs_sha256(jobs),
        "job_count": len(jobs),
        "command_contract": list(CLAUSIFIER_COMMAND_CONTRACT),
        "all_input_statements_as_premises": bool(
            all_input_statements_as_premises
        ),
        "max_problems": int(max_problems),
        "clausifier_source_sha256": _sha256(source_path),
    }
    return payload, _stable_json_sha256(payload)


def _load_resume_cache(path, jobs, resume_contract_sha256):
    cached = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"malformed clause-lifting resume cache at line {line_number}"
                ) from error
            if record.get("resume_contract_sha256") != resume_contract_sha256:
                raise ValueError(
                    "clause-lifting resume cache contract does not match the "
                    "current inputs, E Prover, command, jobs, or source code; "
                    "remove the cache or rerun with --no_resume"
                )
            try:
                index = int(record["index"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"clause-lifting resume cache has invalid index at line "
                    f"{line_number}"
                ) from error
            if index < 0 or index >= len(jobs):
                raise ValueError("clause-lifting resume cache has invalid index")
            if index in cached:
                raise ValueError(
                    f"clause-lifting resume cache repeats job index {index}"
                )
            expected_name, _, expected_variant = jobs[index]
            if (
                record.get("name") != expected_name
                or record.get("variant") != expected_variant
            ):
                raise ValueError(
                    "clause-lifting resume cache does not match current jobs"
                )
            if (
                not isinstance(record.get("lifted"), str)
                or not record["lifted"].strip()
                or not isinstance(record.get("node_names"), list)
            ):
                raise ValueError(
                    f"clause-lifting resume cache has invalid payload at job {index}"
                )
            try:
                clause_count = int(record["clause_count"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"clause-lifting resume cache has invalid clause count at "
                    f"job {index}"
                ) from error
            if clause_count < 1:
                raise ValueError(
                    f"clause-lifting resume cache has empty clauses at job {index}"
                )
            cached[index] = record
    return cached


def _minify(text):
    return re.sub(r"\s+", " ", text).strip()


def _scan_depth(text):
    depth = 0
    quote = None
    escaped = False
    for char in text:
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if quote is not None:
            if char == quote:
                quote = None
            continue
        if char in {"'", '"'}:
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
    return depth


def _strip_outer_parentheses(text):
    text = text.strip()
    while text.startswith("(") and text.endswith(")"):
        depth = 0
        wraps_all = True
        quote = None
        for index, char in enumerate(text):
            if quote is not None:
                if char == quote:
                    quote = None
                continue
            if char in {"'", '"'}:
                quote = char
            elif char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0 and index != len(text) - 1:
                    wraps_all = False
                    break
        if not wraps_all:
            break
        text = text[1:-1].strip()
    return text


def _split_top_level(text, delimiter):
    parts = []
    start = 0
    depth = 0
    quote = None
    escaped = False
    for index, char in enumerate(text):
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if quote is not None:
            if char == quote:
                quote = None
            continue
        if char in {"'", '"'}:
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == delimiter and depth == 0:
            parts.append(text[start:index].strip())
            start = index + 1
    parts.append(text[start:].strip())
    return parts


def _collect_cnf_statements(output):
    statements = []
    current = []
    depth = 0
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not current:
            if not line.lower().startswith("cnf("):
                continue
            current = [line]
            depth = _scan_depth(line)
        else:
            current.append(line)
            depth += _scan_depth(line)
        if depth == 0 and current:
            statement = _minify(" ".join(current))
            if not statement.endswith("."):
                statement += "."
            statements.append(statement)
            current = []
    return statements


def _cnf_body(statement):
    text = statement.strip()
    if not text.lower().startswith("cnf(") or not text.endswith("."):
        raise ValueError(f"not a CNF statement: {text[:80]}")
    inner = text[text.find("(") + 1:-2]
    parts = _split_top_level(inner, ",")
    if len(parts) < 3:
        raise ValueError(f"malformed CNF statement: {text[:80]}")
    return parts[2]


def _top_level_inequality(literal):
    depth = 0
    for index in range(len(literal) - 1):
        char = literal[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif literal[index:index + 2] == "!=" and depth == 0:
            return literal[:index].strip(), literal[index + 2:].strip()
    return None


def _normalize_literal(literal):
    literal = _strip_outer_parentheses(literal)
    inequality = _top_level_inequality(literal)
    if inequality is not None:
        left, right = inequality
        return f"~({left}={right})"
    if literal.startswith("~"):
        atom = _strip_outer_parentheses(literal[1:])
        return f"~({atom})"
    return literal


def _binary_chain(items, connective):
    if not items:
        raise ValueError("cannot build an empty formula")
    result = items[0]
    for item in items[1:]:
        result = f"({result}{connective}{item})"
    return result


def cnf_statements_to_fof(name, cnf_statements):
    clauses = []
    for statement in cnf_statements:
        body = _strip_outer_parentheses(_cnf_body(statement))
        literals = [
            _normalize_literal(item)
            for item in _split_top_level(body, "|")
        ]
        clause = _binary_chain(literals, "|")
        variables = sorted(set(VARIABLE_RE.findall(clause)))
        if variables:
            clause = f"(! [{','.join(variables)}] : {clause})"
        clauses.append(clause)
    formula = _binary_chain(clauses, "&")
    return f"fof({name},axiom,{formula})."


def _replace_role(statement, role):
    text = statement.strip()
    first_comma = text.find(",", 4)
    second_comma = text.find(",", first_comma + 1)
    if not text.startswith("fof(") or first_comma < 0 or second_comma < 0:
        raise ValueError(f"malformed FOF statement: {text[:80]}")
    return text[:first_comma + 1] + role + text[second_comma:]


def _run_clausifier(
    index,
    name,
    statement,
    variant,
    eprover_bin,
    timeout_sec,
    temp_dir,
):
    input_path = osp.join(temp_dir, f"statement_{index:08d}_{variant}.p")
    input_statement = _replace_role(
        statement, "conjecture" if variant == "negated_conjecture" else "axiom"
    )
    with open(input_path, "w", encoding="utf-8") as handle:
        handle.write(input_statement.rstrip() + "\n")
    command = [eprover_bin, *CLAUSIFIER_COMMAND_CONTRACT, input_path]
    try:
        completed = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return index, name, variant, None, "timeout"
    clauses = _collect_cnf_statements(completed.stdout)
    if not clauses:
        stderr = _minify(completed.stderr)[-300:]
        return (
            index,
            name,
            variant,
            None,
            f"no_cnf returncode={completed.returncode} stderr={stderr}",
        )
    try:
        lifted = cnf_statements_to_fof(name, clauses)
        graph = Graph(fof_formula_transformer(lifted), rename=False).graph
        node_names = sorted({node.name for node in graph})
    except Exception as error:
        return index, name, variant, None, f"conversion_error: {error}"
    return index, name, variant, (lifted, len(clauses), node_names), None


def _extend_vocabulary(node_dict, statements):
    added = 0
    for statement in statements:
        graph = Graph(fof_formula_transformer(statement), rename=False).graph
        for node in graph:
            if node.name not in node_dict:
                node_dict[node.name] = len(node_dict)
                added += 1
    return added


def _read_problem_records(path):
    records = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main():
    parser = argparse.ArgumentParser(
        description=(
            "DeepMath-aware clause lifting: build Cl(P) for premises and "
            "Cl(not G) for conjectures with E Prover."
        )
    )
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--eprover_bin", required=True)
    parser.add_argument("--input_statements", default="statements")
    parser.add_argument("--problem_metadata", default="metadata/problems.jsonl")
    parser.add_argument("--output_statements", default="statements_clausal")
    parser.add_argument(
        "--output_conjecture_statements",
        default="statements_clausal_negated",
    )
    parser.add_argument("--input_node_dict", default="node_dict.pkl")
    parser.add_argument("--output_node_dict", default="node_dict_clausal.pkl")
    parser.add_argument("--manifest", default="clause_lifting_manifest.json")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout_sec", type=int, default=30)
    parser.add_argument("--max_problems", type=int, default=0)
    parser.add_argument(
        "--checkpoint_every",
        type=int,
        default=2000,
        help="Persist a deterministic conversion cache every N completed jobs.",
    )
    parser.add_argument("--no_resume", action="store_true")
    parser.add_argument(
        "--all_input_statements_as_premises",
        action="store_true",
        help=(
            "Clausify every formula in input_statements so chronological "
            "full-library retrieval can be reranked by the clause-level model."
        ),
    )
    args = parser.parse_args()

    input_path = osp.join(args.data_root, args.input_statements)
    metadata_path = osp.join(args.data_root, args.problem_metadata)
    input_node_dict_path = osp.join(args.data_root, args.input_node_dict)
    eprover_path = (
        osp.abspath(args.eprover_bin)
        if osp.isfile(args.eprover_bin)
        else shutil.which(args.eprover_bin)
    )
    if not eprover_path:
        raise FileNotFoundError(f"E Prover executable not found: {args.eprover_bin}")
    eprover_path = osp.abspath(eprover_path)
    source = Statements(input_path)
    records = _read_problem_records(metadata_path)
    if args.max_problems > 0:
        records = records[:args.max_problems]

    premise_names = []
    conjecture_names = []
    seen_premises = set()
    seen_conjectures = set()
    for record in records:
        conjecture = record["conjecture"]
        if conjecture not in seen_conjectures:
            conjecture_names.append(conjecture)
            seen_conjectures.add(conjecture)
        for premise in record["premises"]:
            if premise not in seen_premises:
                premise_names.append(premise)
                seen_premises.add(premise)

    if args.all_input_statements_as_premises:
        premise_names = list(source.keys())
        seen_premises = set(premise_names)

    missing = [
        name
        for name in premise_names + conjecture_names
        if name not in source
    ]
    if missing:
        raise KeyError(
            f"{len(missing)} metadata statements are missing; first={missing[0]}"
        )

    jobs = []
    for name in premise_names:
        jobs.append((name, source[name], "positive"))
    for name in conjecture_names:
        jobs.append((name, source[name], "negated_conjecture"))
    input_sha256 = {
        "statements": _sha256(input_path),
        "problem_metadata": _sha256(metadata_path),
        "node_dict": _sha256(input_node_dict_path),
        "eprover": _sha256(eprover_path),
    }
    resume_contract, resume_contract_sha256 = _build_resume_contract(
        jobs=jobs,
        input_sha256=input_sha256,
        all_input_statements_as_premises=(
            args.all_input_statements_as_premises
        ),
        max_problems=args.max_problems,
    )
    cache_path = osp.join(args.data_root, args.manifest + ".resume.jsonl")
    cached = {}
    if not args.no_resume and osp.isfile(cache_path):
        cached = _load_resume_cache(
            cache_path,
            jobs,
            resume_contract_sha256,
        )
        print(
            f"[clause-lift] resume_cache={len(cached)}/{len(jobs)}",
            flush=True,
        )
    print(
        f"[clause-lift] problems={len(records)} premises={len(premise_names)} "
        f"conjectures={len(conjecture_names)} jobs={len(jobs)} "
        f"workers={args.workers} "
        f"eprover={eprover_path}",
        flush=True,
    )

    started = time.time()
    failures = []
    clause_counts = {"positive": {}, "negated_conjecture": {}}
    node_dict = load_pickle(input_node_dict_path)
    new_node_names = set()
    converted_by_index = {}
    for index, record in cached.items():
        converted_by_index[index] = (
            record["name"],
            record["variant"],
            record["lifted"],
            int(record["clause_count"]),
            list(record["node_names"]),
        )
    temp_outputs = {
        "positive": tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix="statements_clausal_",
            suffix=".tmp",
            dir=args.data_root,
            delete=False,
        ),
        "negated_conjecture": tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix="statements_clausal_negated_",
            suffix=".tmp",
            dir=args.data_root,
            delete=False,
        ),
    }
    with tempfile.TemporaryDirectory(prefix="deepmath_clausify_") as temp_dir:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, args.workers)
        ) as executor:
            job_iterator = iter(
                (index, job)
                for index, job in enumerate(jobs)
                if index not in cached
            )
            pending = {}

            def persist_cache():
                temporary = cache_path + ".partial"
                with open(temporary, "w", encoding="utf-8") as handle:
                    for output_index in sorted(converted_by_index):
                        (
                            output_name,
                            output_variant,
                            output_lifted,
                            output_count,
                            output_nodes,
                        ) = converted_by_index[output_index]
                        handle.write(
                            json.dumps(
                                {
                                    "index": output_index,
                                    "name": output_name,
                                    "variant": output_variant,
                                    "lifted": output_lifted,
                                    "clause_count": output_count,
                                    "node_names": output_nodes,
                                    "resume_contract_sha256": (
                                        resume_contract_sha256
                                    ),
                                },
                                sort_keys=True,
                            )
                            + "\n"
                        )
                os.replace(temporary, cache_path)

            def submit_one():
                try:
                    index, (name, statement, variant) = next(job_iterator)
                except StopIteration:
                    return False
                future = executor.submit(
                    _run_clausifier,
                    index,
                    name,
                    statement,
                    variant,
                    eprover_path,
                    args.timeout_sec,
                    temp_dir,
                )
                pending[future] = (index, name, variant)
                return True

            for _ in range(max(1, args.workers) * 4):
                if not submit_one():
                    break

            completed_count = 0
            while pending:
                done, _ = concurrent.futures.wait(
                    pending,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for future in done:
                    expected_index, expected_name, expected_variant = pending.pop(
                        future
                    )
                    try:
                        index, name, variant, payload, error = future.result()
                    except Exception as exception:
                        index, name, variant = (
                            expected_index,
                            expected_name,
                            expected_variant,
                        )
                        payload = None
                        error = f"worker_exception: {exception}"
                    if (
                        index != expected_index
                        or name != expected_name
                        or variant != expected_variant
                    ):
                        index, name, variant = (
                            expected_index,
                            expected_name,
                            expected_variant,
                        )
                        payload = None
                        error = "worker_result_identity_mismatch"
                    completed_count += 1
                    if error is not None:
                        failures.append({
                            "index": index,
                            "name": name,
                            "variant": variant,
                            "error": error,
                        })
                    else:
                        lifted, count, node_names = payload
                        converted_by_index[index] = (
                            name,
                            variant,
                            lifted,
                            count,
                            node_names,
                        )
                    if (
                        args.checkpoint_every > 0
                        and completed_count % args.checkpoint_every == 0
                    ):
                        persist_cache()
                    if completed_count % 500 == 0:
                        print(
                            f"[clause-lift] completed={completed_count}/{len(jobs)} "
                            f"pending={len(pending)} failures={len(failures)}",
                            flush=True,
                        )
                    submit_one()

            if converted_by_index:
                persist_cache()

    failed_indices = [int(item["index"]) for item in failures]
    if len(failed_indices) != len(set(failed_indices)):
        raise RuntimeError("clause-lifting failure accounting contains duplicates")
    accounted_indices = set(converted_by_index) | set(failed_indices)
    expected_indices = set(range(len(jobs)))
    if accounted_indices != expected_indices:
        missing_indices = sorted(expected_indices - accounted_indices)
        extra_indices = sorted(accounted_indices - expected_indices)
        raise RuntimeError(
            "clause-lifting job accounting mismatch: "
            f"missing={missing_indices[:10]} extra={extra_indices[:10]}"
        )

    # Worker completion order is nondeterministic. Emit formulas in original
    # job order so corpus hashes are reproducible across machines and runs.
    for index in sorted(converted_by_index):
        name, variant, lifted, count, node_names = converted_by_index[index]
        temp_outputs[variant].write(lifted.rstrip() + "\n")
        clause_counts[variant][name] = count
        new_node_names.update(node_names)

    for handle in temp_outputs.values():
        handle.close()

    manifest_path = osp.join(args.data_root, args.manifest)
    manifest = {
        "input_statements": input_path,
        "input_sha256": input_sha256,
        "eprover_path": eprover_path,
        "output_statements": osp.join(args.data_root, args.output_statements),
        "output_conjecture_statements": osp.join(
            args.data_root, args.output_conjecture_statements
        ),
        "problems": len(records),
        "premises": len(premise_names),
        "conjectures": len(conjecture_names),
        "jobs": len(jobs),
        "converted_jobs": len(converted_by_index),
        "cached_jobs": len(cached),
        "attempted_jobs": len(jobs) - len(cached),
        "failed_jobs": len(failures),
        "failures": failures,
        "clause_counts": clause_counts,
        "seconds": time.time() - started,
        "all_input_statements_as_premises": (
            args.all_input_statements_as_premises
        ),
        "command_contract": list(CLAUSIFIER_COMMAND_CONTRACT),
        "resume_contract": resume_contract,
        "resume_contract_sha256": resume_contract_sha256,
        "deterministic_output_order": True,
        "resumable_conversion_cache": True,
    }
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    if failures:
        for handle in temp_outputs.values():
            try:
                os.remove(handle.name)
            except FileNotFoundError:
                pass
        raise RuntimeError(
            f"clausification failed for {len(failures)} required jobs; "
            f"see {manifest_path}. No mixed clausal/original corpus was written."
        )

    output_path = osp.join(args.data_root, args.output_statements)
    os.replace(temp_outputs["positive"].name, output_path)
    conjecture_output_path = osp.join(
        args.data_root, args.output_conjecture_statements
    )
    os.replace(
        temp_outputs["negated_conjecture"].name,
        conjecture_output_path,
    )
    vocab_added = 0
    for node_name in sorted(new_node_names):
        if node_name not in node_dict:
            node_dict[node_name] = len(node_dict)
            vocab_added += 1
    node_dict_path = osp.join(args.data_root, args.output_node_dict)
    with open(node_dict_path, "wb") as handle:
        pickle.dump(node_dict, handle)
    manifest["vocab_size"] = len(node_dict)
    manifest["vocab_added"] = vocab_added
    manifest["output_sha256"] = {
        "statements": _sha256(output_path),
        "conjecture_statements": _sha256(conjecture_output_path),
        "node_dict": _sha256(node_dict_path),
    }
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    try:
        os.remove(cache_path)
    except FileNotFoundError:
        pass
    print(
        f"[clause-lift] wrote={output_path} conjectures={conjecture_output_path} "
        f"node_dict={node_dict_path} "
        f"vocab_added={vocab_added} seconds={manifest['seconds']:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
