"""Regenerate both candidate sets without access to the archived model or its cache."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from journal_r45_replay import check, digest, fixtures, object_digest, pack_graph, record_identity, write_row
from r45_data import Corpus, ROOT
from r45_compiler import compile_pair, STRICT_IDS, REL_NAMES, verify_relation


def unique(records):
    result = {}
    for item in records:
        key = record_identity(item)
        if key in result:
            raise ValueError(f"Repeated witness identity {key}")
        result[key] = item
    return result


def run(args):
    corpus = Corpus(args.data)
    rows = corpus.rows("test")
    expected = None
    if args.reference:
        with args.reference.open(encoding="utf-8-sig") as source:
            expected = list(csv.DictReader(source))
        if len(rows) != len(expected):
            raise ValueError("Reference and split differ in length")
    checks = {}
    for name, pair, record, verdict in fixtures():
        checks[name] = check(pair, json.loads(json.dumps(record))) == verdict
    if not all(checks.values()):
        raise ValueError(f"Replay fixtures failed: {checks}")
    examples = []
    if expected is not None:
        examples = json.loads(Path(__file__).with_name("reference_examples.json").read_text(encoding="utf-8"))
        for item in examples:
            rec = item["record"]
            if not verify_relation(corpus.graph(item["q"]), corpus.graph(item["p"]),
                                   rec["source_node"], rec["target_node"], REL_NAMES.index(rec["relation"]),
                                   rec["metadata"], rec["certificate"]):
                raise ValueError(f"Historical certificate rejected: {item['q']} / {item['p']}")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    strict = [REL_NAMES[k] for k in STRICT_IDS]
    totals, structural = Counter(), Counter()
    mismatches = []
    compared = 0
    stream = (out / "certificates.jsonl").open("x", encoding="utf-8") if args.export else None
    try:
        for idx, (q, p, label) in enumerate(rows[:args.limit]):
            left, right = corpus.graph(q), corpus.graph(p)
            indexed = compile_pair(left, right, True)
            brute = compile_pair(left, right, True, enumerate_all=True)
            if unique(indexed["records"]) != unique(brute["records"]):
                raise ValueError(f"Record mismatch at test:{idx} {q} {p}")
            counts = Counter(rec["relation"] for rec in indexed["records"])
            totals.update(counts)
            group_counts = Counter()
            for relation, members_q, members_p in indexed["groups"]:
                group_counts[REL_NAMES[relation]] += len(members_q) * len(members_p)
            structural.update(group_counts)
            if expected is not None:
                ref = expected[idx]
                if [q, p, label] != [ref["conjecture"], ref["premise"], int(ref["y_true"])]:
                    raise ValueError(f"Different row order at test:{idx}")
                for name in REL_NAMES:
                    value = counts[name] if name in strict else group_counts[name]
                    target = int(ref["count:" + name])
                    if value != target:
                        mismatches.append([idx, q, p, name, value, target])
            if stream:
                write_row(stream, dict(pair_id=f"test:{idx}", conjecture=q, premise=p,
                                       graphs=[pack_graph(left), pack_graph(right)], records=indexed["records"]))
            compared += 1
    finally:
        if stream:
            stream.close()
    if not compared:
        raise ValueError("Empty test input")
    report = dict(implementation="R45 reference reconstruction", pairs=compared,
                  ordered_rows_sha256=object_digest(rows[:args.limit]),
                  statements_sha256=digest(args.data / "statements"),
                  fixtures=checks, archived_certificates_verified=len(examples),
                  replayed_records=sum(totals.values()),
                  strict_by_type=dict(totals), structural_by_type=dict(structural),
                  indexed_equals_exhaustive=True, historical_counts_checked=expected is not None,
                  count_differences=len(mismatches), first_differences=mismatches[:12])
    if expected is not None:
        report["reference_sha256"] = digest(args.reference)
    (out / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if mismatches:
        raise SystemExit("Reference count differences detected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--reference", type=Path, default=Path(__file__).with_name("reference_counts.csv"))
    parser.add_argument("--no-reference", dest="reference", action="store_const", const=None)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--export", action="store_true", help="Include source graphs and certificates in JSONL")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    run(args)
