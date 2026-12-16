"""Preserve E outputs and trace refutation leaves to selected MPTP premises."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import sys
import time


SUCCESS = {"theorem", "unsatisfiable", "contradictoryaxioms"}
PROOF_BLOCK = re.compile(
    r"(?im)^[#%]\s*SZS output start\s+(\S+)[^\r\n]*\r?\n"
    r"([\s\S]*?)^[#%]\s*SZS output end\s+\1\b"
)
ANNOTATED = re.compile(r"^(cnf|fof|tff)\s*\(([\s\S]*)\)\s*\.$", re.I)
IDENTIFIER = re.compile(r"[A-Za-z0-9_.$-]+|'(?:[^'\\]|\\.|'')*'")


def split_fields(text):
    """Split arguments, respecting quoted atoms and TSTP lists."""
    parts, punctuation = [], []
    quote = None
    escaped = False
    start = 0
    for i, char in enumerate(text):
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif char in "'\"":
            quote = char
        elif char in "([{":
            punctuation.append(char)
        elif char in ")]}":
            if not punctuation or punctuation.pop() != {")": "(", "]": "[", "}": "{"}[char]:
                raise ValueError("unbalanced TSTP arguments")
        elif char == "," and not punctuation:
            parts.append(text[start:i].strip())
            start = i + 1
    if quote or punctuation:
        raise ValueError("unfinished TSTP argument")
    if text.strip():
        parts.append(text[start:].strip())
    return parts


def atom(text):
    if not IDENTIFIER.fullmatch(text):
        raise ValueError(f"unsupported identifier: {text}")
    return text.removeprefix("'").removesuffix("'").replace("''", "'").replace("\\'", "'")


def source_leaves(source):
    """Yield file or named-parent references from E's usual proof annotations."""
    if source.startswith("file(") and source.endswith(")"):
        fields = split_fields(source[5:-1])
        if len(fields) != 2:
            raise ValueError(f"unsupported file source: {source}")
        yield "input", atom(fields[1])
    elif source.startswith("inference(") and source.endswith(")"):
        fields = split_fields(source[10:-1])
        if len(fields) != 3 or not fields[2].startswith("[") or not fields[2].endswith("]"):
            raise ValueError(f"unsupported inference source: {source}")
        for parent in split_fields(fields[2][1:-1]):
            yield from source_leaves(parent)
    elif re.fullmatch(r"(?:theory\((?:equality|ac)\)|introduced\((?:tautology|definition)(?:\s*,.*)?\))", source):
        yield "introduced", source
    else:
        yield "parent", atom(source)


def audit_proof(proof, selected, conjecture):
    from eprover_experiment.mptp import split_tptp_statements

    nodes = {}
    for sentence in split_tptp_statements(proof):
        match = ANNOTATED.fullmatch(sentence)
        if not match:
            raise ValueError(f"unsupported TSTP record: {sentence[:100]}")
        fields = split_fields(match[2])
        if len(fields) < 4:
            raise ValueError(f"missing source annotation: {fields[0]}")
        name = atom(fields[0])
        if name in nodes:
            raise ValueError(f"duplicate derivation identifier: {name}")
        nodes[name] = fields
    false_nodes = [
        name for name, fields in nodes.items()
        if re.fullmatch(r"\(*\s*\$false\s*\)*", fields[2])
    ]
    if len(false_nodes) != 1:
        raise ValueError(f"expected one explicit refutation root, found {len(false_nodes)}")

    seen, visiting, leaves, introduced = set(), set(), set(), set()
    edges = []

    def visit(name):
        if name in seen:
            return
        if name in visiting:
            raise ValueError(f"cycle in proof at {name}")
        visiting.add(name)
        if name not in nodes:
            raise ValueError(f"missing proof parent: {name}")
        source = nodes[name][3]
        references = list(source_leaves(source))
        if not references:
            raise ValueError(f"unattributed proof node: {name}")
        for kind, value in references:
            if kind == "input":
                leaves.add(value)
            elif kind == "parent":
                edges.append([name, value])
                visit(value)
            else:
                introduced.add(name)
        visiting.remove(name)
        seen.add(name)

    visit(false_nodes[0])
    ranks = {name: rank for rank, name in enumerate(selected, 1)}
    used = [{"name": name, "rank": rank} for name, rank in ranks.items() if name in leaves]
    unmapped = sorted(leaves.difference(ranks, {conjecture}))
    return {
        "status": "mapped" if not unmapped else "unmapped_input",
        "root": false_nodes[0], "input_leaves": sorted(leaves), "used_premises": used,
        "unmapped_input_leaves": unmapped, "conjecture_in_ancestry": conjecture in leaves,
        "ancestor_count": len(seen), "derivation_edges": edges, "introduced_nodes": sorted(introduced),
    }


def check_output(output, selected, conjecture):
    matches = [match for match in PROOF_BLOCK.finditer(output) if "refutation" in match[1].lower()]
    if len(matches) != 1:
        return None, {"status": "missing_or_ambiguous_refutation", "blocks": len(matches)}
    proof = matches[0][2].strip() + "\n"
    try:
        result = audit_proof(proof, selected, conjecture)
    except ValueError as error:
        result = {"status": "unsupported_trace", "reason": str(error)}
    return proof, result


def run_problem(name, ranking, args, directory):
    from eprover_experiment.mptp import parse_problem, write_selected_problem

    problem = parse_problem(name, args.chainy_dir)
    if not isinstance(ranking, list) or not all(isinstance(value, str) for value in ranking):
        raise ValueError(f"{name}: expected an ordered list of premise names")
    local = [candidate for candidate in dict.fromkeys(ranking) if candidate in problem.axioms]
    if not local:
        raise ValueError(f"{name}: ranking contains no local premise")
    proof_attempt = None
    attempts = []
    for k in args.cutoffs:
        selected = local[:k]
        problem_path = directory / f"k{k}.p"
        write_selected_problem(problem, selected, problem_path)
        if args.archive:
            archived = args.archive / name
            if problem_path.read_text(encoding="utf-8") != (archived / problem_path.name).read_text(encoding="utf-8"):
                raise ValueError(f"{name} K={k}: archived prover input differs from frozen ranking")
            stdout = (archived / f"k{k}.stdout").read_bytes()
            stderr_path = archived / f"k{k}.stderr"
            stderr = stderr_path.read_bytes() if stderr_path.is_file() else b""
            exit_code, wall_seconds = None, None
        else:
            command = [str(args.eprover.resolve())]
            if args.strategy != "none":
                command.append(f"--{args.strategy}-schedule")
            command += [
                "--free-numbers", "-s", "-R", "-p", f"--cpu-limit={args.seconds}",
                f"--memory-limit={args.memory}", "--tstp-format", problem_path.name,
            ]
            started = time.monotonic()
            try:
                process = subprocess.run(
                    command, cwd=directory, capture_output=True, timeout=args.seconds + 15, check=False,
                )
                stdout, stderr, exit_code = process.stdout, process.stderr, process.returncode
            except subprocess.TimeoutExpired as error:
                stdout, stderr, exit_code = error.stdout or b"", error.stderr or b"", None
            wall_seconds = time.monotonic() - started
        (directory / f"k{k}.stdout").write_bytes(stdout)
        (directory / f"k{k}.stderr").write_bytes(stderr)
        output = stdout.decode("utf-8", "replace")
        states = re.findall(r"\bSZS status\s+([A-Za-z]+)", output)
        status = states[-1] if states else ("Timeout" if exit_code is None and not args.archive else "Unknown")
        solved = (args.archive is not None or exit_code is not None) and status.lower() in SUCCESS
        attempts.append({
            "k": k, "ordered_premises": selected, "status": status,
            "solved": bool(solved), "exit_code": exit_code, "wall_seconds": wall_seconds,
        })
        if solved:
            proof, proof_attempt = check_output(output, selected, problem.conjecture_name)
            if proof:
                (directory / "proof.tstp").write_text(proof, encoding="utf-8")
            break
    return {
        "problem": name, "conjecture": problem.conjecture_name, "attempts": attempts,
        "proved": any(attempt["solved"] for attempt in attempts), "provenance": proof_attempt,
    }


def witness_overlap(row, witness_pairs):
    provenance = row["provenance"]
    if not provenance or provenance["status"] != "mapped":
        return None
    selected = set(row["attempts"][-1]["ordered_premises"])
    used = {leaf["name"] for leaf in provenance["used_premises"]}
    counts = witness_pairs.get(row["problem"], {})
    covered = selected.intersection(counts)
    witnessed = {name for name in covered if counts[name] > 0}
    common = used.intersection(witnessed)
    return {
        "selected": len(selected), "used": len(used),
        "selected_with_record_export": len(covered),
        "used_with_record_export": len(used.intersection(covered)),
        "witnessed_selected": len(witnessed), "witnessed_used": len(common),
        "witnessed_used_premises": sorted(common),
        "witness_share_among_used": (
            len(common) / len(used) if used and used.issubset(covered) else None
        ),
        "used_share_among_witnessed_selected": (
            len(common) / len(witnessed) if witnessed and covered == selected else None
        ),
    }


def main():
    sys.path.insert(0, str(Path.cwd()))
    from eprover_experiment.common import atomic_write_json, load_json_or_jsonl, sha256_file

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rankings", type=Path, required=True)
    parser.add_argument("--problems", type=Path, required=True)
    parser.add_argument("--chainy-dir", type=Path, required=True)
    parser.add_argument("--eprover", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cutoffs", type=int, nargs="+", default=[32, 64, 128, 256, 512, 1024])
    parser.add_argument("--seconds", type=int, default=10)
    parser.add_argument("--memory", type=int, default=10000)
    parser.add_argument("--strategy", choices=("satauto", "auto", "none"), default="satauto")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--archive", type=Path, help="directory of NAME/kK.stdout and NAME/kK.p from a prior run")
    parser.add_argument("--witness-pairs", type=Path, help="nested JSON mapping problem and premise IDs to consumed record counts")
    args = parser.parse_args()
    if min(args.cutoffs + [args.seconds, args.memory, args.workers]) < 1 or (args.limit is not None and args.limit < 1):
        parser.error("cutoffs and resource limits must be positive")
    if sorted(set(args.cutoffs)) != args.cutoffs:
        parser.error("cutoffs must be unique and increasing")
    if not args.archive and (not args.eprover or not args.eprover.is_file()):
        parser.error("--eprover must point to an executable when no archive is supplied")
    problems = load_json_or_jsonl(args.problems)
    if not isinstance(problems, list):
        parser.error("--problems must contain a list of problem IDs")
    problems = problems[:args.limit] if args.limit is not None else problems
    rankings = json.loads(args.rankings.read_text(encoding="utf-8"))
    if any(not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_+-]+", name) for name in problems):
        parser.error("problem IDs must be MPTP file stems")
    if not problems or len(problems) != len(set(problems)):
        parser.error("expected a nonempty list of unique problem IDs")
    if any(name not in rankings for name in problems):
        parser.error("frozen rankings are missing selected problems")
    witness_pairs = None
    if args.witness_pairs:
        witness_pairs = json.loads(args.witness_pairs.read_text(encoding="utf-8"))
        if not isinstance(witness_pairs, dict) or any(
            not isinstance(per_problem, dict) or any(
                type(count) is not int or count < 0 for count in per_problem.values()
            )
            for per_problem in witness_pairs.values()
        ):
            parser.error("--witness-pairs must map problem IDs to premise-to-count objects")
    args.out.mkdir(parents=True, exist_ok=False)
    metadata = {
        "ranking_sha256": sha256_file(args.rankings), "problems_sha256": sha256_file(args.problems),
        "eprover_sha256": sha256_file(args.eprover) if args.eprover else None,
        "mode": "archived" if args.archive else "run", "cutoffs": args.cutoffs, "seconds": args.seconds,
        "memory_mb": args.memory, "strategy": args.strategy, "problems": problems,
        "witness_pairs_sha256": sha256_file(args.witness_pairs) if args.witness_pairs else None,
    }
    atomic_write_json(metadata, args.out / "manifest.json")

    def evaluate(name):
        directory = args.out / name
        directory.mkdir()
        row = run_problem(name, rankings[name], args, directory)
        if witness_pairs is not None:
            row["witness_overlap"] = witness_overlap(row, witness_pairs)
        atomic_write_json(row, directory / "result.json")
        print(f"{name}: {row['provenance']['status'] if row['proved'] else 'unsolved'}", flush=True)
        return name, row

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        rows = dict(executor.map(evaluate, problems))
    counts = Counter(row["provenance"]["status"] if row["proved"] else "unsolved" for row in rows.values())
    atomic_write_json(rows, args.out / "proof_audit_outcomes.json")
    overlap_summary = {}
    if witness_pairs is not None:
        for metric in ("witness_share_among_used", "used_share_among_witnessed_selected"):
            values = [
                row["witness_overlap"][metric]
                for row in rows.values()
                if row["witness_overlap"] and row["witness_overlap"][metric] is not None
            ]
            overlap_summary[metric] = {
                "problems": len(values), "mean": sum(values) / len(values) if values else None
            }
    atomic_write_json({
        "counts": dict(counts), "solved": sum(row["proved"] for row in rows.values()),
        "scope": "refutation ancestry and premise-ID mapping",
        "problems": len(rows), "witness_overlap": overlap_summary,
    }, args.out / "proof_audit_summary.json")


if __name__ == "__main__":
    main()
