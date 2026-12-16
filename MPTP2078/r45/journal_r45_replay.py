"""Export r45 certificates matched to a completed Full run's frozen test cache."""

import argparse
from collections import Counter
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n")


def digest(path):
    with path.open("rb") as stream:
        value = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def object_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def pack_graph(graph):
    return [
        dict(id=node.id, name=node.name, kind=node.kind, polarity=node.polarity,
             is_literal_root=node.is_literal_root, bound=node.quantifer is not None,
             children=[child.id for child in node.children],
             parents=[parent.id for parent in node.parents])
        for node in graph
    ]


def unpack_graph(rows):
    nodes = [
        SimpleNamespace(id=row["id"], name=row["name"], kind=row["kind"],
                        polarity=row["polarity"], is_literal_root=row["is_literal_root"],
                        quantifer=True if row["bound"] else None)
        for row in rows
    ]
    for index, (node, row) in enumerate(zip(nodes, rows)):
        if node.id != index:
            raise ValueError("Graph node IDs must match their positions")
        node.children = [nodes[i] for i in row["children"]]
        node.parents = [nodes[i] for i in row["parents"]]
    return nodes


@lru_cache(maxsize=2)
def unpack_pair(serialized):
    return tuple(unpack_graph(graph) for graph in json.loads(serialized))


def check(pair, record):
    from r45_compiler import REL_NAMES, STRICT_IDS, verify_relation

    left, right = unpack_pair(json.dumps(pair["graphs"], separators=(",", ":")))
    try:
        relation = REL_NAMES.index(record["relation"])
        i, j = record["source_node"], record["target_node"]
        if relation not in STRICT_IDS or not (0 <= i < len(left) and 0 <= j < len(right)):
            return False
        if relation == 3 and record["metadata"].get("domain") not in ("atom", "term"):
            return False
        return verify_relation(left, right, i, j, relation, record["metadata"], record["certificate"])
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, RecursionError):
        return False


def record_identity(record):
    metadata = record["metadata"]
    return json.dumps(
        [record["relation"], record["source_node"], record["target_node"],
         metadata.get("domain"), metadata.get("equality_formula"), metadata.get("target_path")],
        separators=(",", ":"),
    )


def fixture_graph(*specs):
    parents = [[] for spec in specs]
    for index, (_, _, children) in enumerate(specs):
        for child in children:
            if index not in parents[child]:
                parents[child].append(index)
    return [
        dict(id=i, kind=kind, name=name, children=list(children), parents=parents[i],
             bound=False, polarity=1, is_literal_root=kind in (2, 6) and not parents[i])
        for i, (kind, name, children) in enumerate(specs)
    ]


def fixtures():
    left = fixture_graph((2, "p", (1,)), (0, "X", ()))
    right = fixture_graph((2, "p", (1,)), (1, "a", ()))
    right[0]["polarity"] = -1
    pair = dict(graphs=[left, right])
    constant = ("f", "term:a", ())
    accepted = dict(
        relation="complementary_literal", source_node=0, target_node=0, metadata={},
        certificate=dict(trace=[("decompose", "atom:p", 1), ("bind", "Q:free:X", constant)],
                         substitution=[("Q:free:X", constant)]),
    )
    yield "complement", pair, accepted, True
    yield "rooted_unification", pair, dict(accepted, relation="unifiable", metadata={"domain": "atom"}), True
    yield "wrong_endpoint", pair, dict(accepted, target_node=1), False
    same_polarity = deepcopy(pair)
    same_polarity["graphs"][1][0]["polarity"] = 1
    yield "wrong_polarity", same_polarity, accepted, False
    yield "wrong_substitution", pair, dict(accepted, certificate=dict(accepted["certificate"], substitution=[])), False
    truncated = dict(accepted["certificate"], trace=accepted["certificate"]["trace"][:1])
    yield "truncated_trace", pair, dict(accepted, certificate=truncated), False

    equality = fixture_graph((6, "=", (1, 2)), (1, "a", ()), (1, "b", ()))
    for relation, side, selected, remaining in (
        ("equality_lhs", "lhs", "a", "b"),
        ("equality_rhs", "rhs", "b", "a"),
    ):
        target = fixture_graph((2, "q", (1,)), (1, selected, ()))
        equality_pair = dict(graphs=[equality, target])
        metadata = dict(equality_formula="Q", equality_root=0, selected_side=side, equality_polarity=1,
                        target_formula="C", target_root=1, target_path=[0],
                        remaining_term=("f", f"term:{remaining}", ()))
        record = dict(relation=relation, source_node=0, target_node=1, metadata=metadata,
                      certificate=dict(trace=[("delete",)], substitution=[]))
        yield relation, equality_pair, record, True
        if side == "lhs":
            yield "wrong_equality_side", equality_pair, dict(record, metadata=dict(metadata, selected_side="rhs")), False
            yield "wrong_occurrence_path", equality_pair, dict(record, metadata=dict(metadata, target_path=[1])), False

    repeated = fixture_graph((2, "p", (1, 1)), (0, "X", ()))
    cyclic = fixture_graph((2, "p", (1, 2)), (0, "Y", ()), (2, "f", (1,)))
    variable = ("v", "C:free:Y")
    term = ("f", "term:f", (variable,))
    certificate = dict(trace=[("decompose", "atom:p", 2), ("bind", "Q:free:X", variable),
                              ("bind", "C:free:Y", term)],
                       substitution=[("C:free:Y", term), ("Q:free:X", term)])
    occurs_check = dict(relation="unifiable", source_node=0, target_node=0,
                        metadata={"domain": "atom"}, certificate=certificate)
    yield "occurs_check", dict(graphs=[repeated, cyclic]), occurs_check, False


def every_candidate(left_terms, right_terms):
    for left_node, left_term in left_terms:
        for right_node, right_term in right_terms:
            yield left_node, left_term, right_node, right_term


def compile_records(compiler, left, right):
    indexed = compiler.compile_pair(left, right, keep_records=True)
    index = compiler.candidates
    try:
        compiler.candidates = every_candidate
        exhaustive = compiler.compile_pair(left, right, keep_records=True)
    finally:
        compiler.candidates = index
    for batch in (indexed, exhaustive):
        for record in batch["records"]:
            record["record_id"] = record_identity(record)
    return indexed, exhaustive


def choose(paths, description, option):
    candidates = sorted(set(paths))
    if len(candidates) != 1:
        details = "\n".join(str(path) for path in candidates)
        raise ValueError(f"Found {len(candidates)} {description}; pass {option} explicitly.\n{details}")
    return candidates[0]


def pinned_run(args):
    source = {name: digest(args.r45_dir / name) for name in ("r45_compiler.py", "r45_model.py")}

    def matches(summary):
        identity = summary.get("spec", {}).get("source", {}).get("supplementary_extension", {})
        return summary.get("status") == "complete" and all(identity.get(k) == v for k, v in source.items())

    if args.run is None:
        pattern = f"witness/full/seed_{args.seed}/summary.json"
        args.run = choose(
            (path.parent for path in args.search_root.rglob(pattern) if matches(read_json(path))),
            "matching completed Full runs", "--run",
        )
    summary = read_json(args.run / "summary.json")
    spec = summary["spec"]
    if not matches(summary) or spec["source"].get("ablation", {}).get("variant") != "full":
        raise ValueError(f"Run does not match the installed r45 Full source: {args.run}")
    if digest(args.run / "best_validation_acc.pt") != summary["checkpoint_sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    predictions_file = args.run / "test_predictions.json"
    if digest(predictions_file) != summary["predictions_sha256"]:
        raise ValueError("Prediction checksum mismatch")
    predictions = read_json(predictions_file)
    rows = list(map(list, zip(predictions["conjecture"], predictions["premise"], predictions["y_true"])))
    if (predictions["checkpoint_sha256"] != summary["checkpoint_sha256"]
            or predictions["spec_sha256"] != object_digest(spec)
            or predictions["test_split_sha256"] != spec["inputs"]["test"]
            or predictions["pairs_sha256"] != spec["rows_sha256"]["test"]
            or object_digest(rows) != spec["rows_sha256"]["test"]):
        raise ValueError("Predictions do not match the checkpoint and ordered test rows")
    return summary, rows


def export(args):
    summary, rows = pinned_run(args)
    spec = summary["spec"]
    if args.cache is None:
        args.cache = choose(
            (path.parent for path in (args.run.parents[2] / "compiled_cache").glob("*/CACHE_MANIFEST.json")
             if read_json(path)["spec"]["rows_sha256"] == spec["rows_sha256"]
             and read_json(path)["spec"]["source"].get("supplementary_extension")
             == spec["source"]["supplementary_extension"]),
            "matching compiled caches", "--cache",
        )
    manifest_file = args.cache / "CACHE_MANIFEST.json"
    manifest = read_json(manifest_file)
    for key in ("inputs", "rows_sha256"):
        if manifest["spec"][key] != spec[key]:
            raise ValueError(f"Cache and Full run disagree on {key}")
    if manifest["spec"]["source"].get("supplementary_extension") != spec["source"]["supplementary_extension"]:
        raise ValueError("Cache compiler version differs from the Full run")
    if args.project is None:
        projects = [path for path in args.r45_dir.parents if (path / "original_v72/data/statements").is_file()]
        if not projects:
            projects = [
                path.parent.parent.parent for path in args.search_root.rglob("original_v72/data/statements")
                if digest(path) == spec["inputs"]["statements"]
                and any((directory / "rerun_data.py").is_file()
                        for directory in (path.parent.parent.parent, path.parent.parent.parent / "experiments"))
            ]
        args.project = choose(projects, "projects with the frozen parser and data", "--project")
    data_root = args.project / "original_v72/data"
    for asset in ("statements", "node_dict.pkl"):
        if digest(data_root / asset) != spec["inputs"][asset]:
            raise ValueError(f"Data checksum mismatch: {asset}")
    sys.path[:0] = [str(path) for path in
                    (args.r45_dir, args.project / "original_v72", args.project / "experiments", args.project)]
    import r45_compiler as compiler
    from rerun_data import Statements, load_pickle, original_formula
    from rerun_utils import torch_load

    statements = Statements(str(data_root / "statements"))
    vocabulary = load_pickle(str(data_root / "node_dict.pkl"))

    @lru_cache(maxsize=4096)
    def graph(name):
        value, _ = original_formula(statements[name], vocabulary)
        return value

    stop = len(rows) if args.limit is None else min(args.limit, len(rows))
    print(f"[r45] Exporting {stop}/{len(rows)} pairs from {args.run}", flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "pairs.jsonl").open("x", encoding="utf-8") as stream:
        emitted = 0
        for shard in manifest["splits"]["test"]:
            if emitted == stop:
                break
            start, end = shard["start"], shard["stop"]
            if start != emitted or end <= start or end > len(rows):
                raise ValueError("Invalid frozen test shard range")
            filename = shard["file"]
            shard_path = args.cache / filename
            if digest(shard_path) != manifest["files"][filename]:
                raise ValueError(f"Cache shard checksum mismatch: {shard_path}")
            packed = torch_load(shard_path, mmap=True)
            for index in range(start, min(end, stop)):
                q, p, label = rows[index]
                left, right = graph(q), graph(p)
                indexed, exhaustive = compile_records(compiler, left, right)
                begin, finish = map(int, packed["offsets"][index - start:index - start + 2])
                source, target = packed["indices"][:, begin:finish].tolist()
                stored = Counter(
                    (i, j, rel, w) for i, j, rel, w in
                    zip(source, target, packed["types"][begin:finish].tolist(),
                        packed["weights"][begin:finish].tolist())
                    if rel in compiler.STRICT_IDS and w != 0
                )
                projected = Counter(tuple(edge) for edge in indexed["edges"] if edge[2] in compiler.STRICT_IDS)
                if stored != projected:
                    raise ValueError(f"Recompiled strict edges differ from cached model inputs for row {index}: {q}, {p}")
                write_row(stream, dict(
                    pair_id=f"test:{index}", pair=dict(conjecture=q, premise=p, label=label,
                                                      graphs=[pack_graph(left), pack_graph(right)]),
                    consumed=indexed["records"], indexed=indexed["records"], exhaustive=exhaustive["records"],
                ))
                emitted += 1
            print(f"[r45] pairs={emitted}/{stop}", flush=True)
        if emitted != stop:
            raise ValueError(f"Exported {emitted} of {stop} requested rows")

    with (args.out / "fixtures.jsonl").open("x", encoding="utf-8") as stream:
        for name, pair, record, expected in fixtures():
            write_row(stream, dict(fixture_id=name, pair=pair, record=record, expected=expected))
    with (args.out / "provenance.json").open("x", encoding="utf-8") as stream:
        write_row(stream, dict(
            method="strict certificates reconstructed from pinned compiler and matched by cached edge multiplicity",
            run=str(args.run), checkpoint_sha256=summary["checkpoint_sha256"],
            source=spec["source"]["supplementary_extension"], test_rows_sha256=spec["rows_sha256"]["test"],
            test_cache=str(args.cache), cache_manifest_sha256=digest(manifest_file),
            audited_pairs=stop, total_test_pairs=len(rows),
        ))
    base = Path(__file__).resolve().parent
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join((str(args.r45_dir), str(base))))
    subprocess.run(
        [sys.executable, str(base / "journal_replay_audit.py"), "--pairs", "pairs.jsonl",
         "--fixtures", "fixtures.jsonl", "--replayer", "journal_r45_replay:check",
         "--out", "replay_audit.json"],
        check=True, cwd=args.out, env=environment,
    )
    report = read_json(args.out / "replay_audit.json")
    mismatches = [row["fixture_id"] for row in report["fixtures"] if row["expected"] != row["accepted"]]
    print(f"[r45] Report: {args.out / 'replay_audit.json'}", flush=True)
    if mismatches:
        raise ValueError(f"Unexpected fixture verdicts: {', '.join(mismatches)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r45-dir", type=Path, required=True)
    parser.add_argument("--search-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Use the first N frozen test rows")
    parser.add_argument("--seed", type=int, default=42, help="Seed for automatic run discovery")
    parser.add_argument("--run", type=Path, help="Completed Full seed directory containing summary.json")
    parser.add_argument("--cache", type=Path, help="Cache directory containing CACHE_MANIFEST.json")
    parser.add_argument("--project", type=Path, help="Base project containing original_v72/data")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    for name in ("r45_dir", "search_root", "out", "run", "cache", "project"):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).resolve())
    try:
        export(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"[r45] {error}\n")


if __name__ == "__main__":
    main()
