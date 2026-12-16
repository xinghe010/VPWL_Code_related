"""Check a saved audit export against independently reloaded formula graphs."""
import argparse
import json
from pathlib import Path
from journal_r45_replay import pack_graph, record_identity
from r45_data import Corpus, ROOT
from r45_compiler import compile_pair, verify_record


def verify_export(path, corpus, limit=None):
    rows = corpus.rows("test")[:limit]
    accepted = 0
    with path.open(encoding="utf-8") as source:
        for index, (line, (q, p, _)) in enumerate(zip(source, rows, strict=True)):
            entry = json.loads(line)
            if (entry["pair_id"], entry["conjecture"], entry["premise"]) != (f"test:{index}", q, p):
                raise ValueError(f"Unexpected row at test:{index}")
            left, right = corpus.graph(q), corpus.graph(p)
            if entry["graphs"] != [pack_graph(left), pack_graph(right)]:
                raise ValueError(f"Graph mismatch at test:{index}")
            expected = compile_pair(left, right, keep_records=True, enumerate_all=True)["records"]
            keys = {record_identity(record) for record in expected}
            for record in entry["records"]:
                key = record_identity(record)
                if key not in keys or not verify_record(left, right, record):
                    raise ValueError(f"Unexpected, duplicate or invalid certificate at test:{index}")
                keys.remove(key)
                accepted += 1
            if keys:
                raise ValueError(f"Missing records at test:{index}")
    if not rows:
        raise ValueError("Empty input")
    return {"pairs": len(rows), "verified": accepted}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("certificates", type=Path)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--limit", type=int, help="Use the same prefix length as audit.py")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    print(json.dumps(verify_export(args.certificates, Corpus(args.data), args.limit)))
