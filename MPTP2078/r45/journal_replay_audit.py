"""Compare consumed and enumerated witness records and call the server replayer."""

import argparse
from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path
import sys


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def record_key(record):
    return record["relation"], record["record_id"]


def index(records):
    indexed = {record_key(record): record for record in records}
    if len(indexed) != len(records):
        raise ValueError("duplicate canonical record in pair export")
    return indexed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True, help="one JSON object per pair, see run notes")
    parser.add_argument("--fixtures", type=Path, required=True, help="valid and tampered records with expected verdicts")
    parser.add_argument("--replayer", required=True, help="importable module:function(pair, record) -> bool")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    module, separator, routine = args.replayer.partition(":")
    if not separator:
        parser.error("--replayer expects module:function")
    sys.path.insert(0, str(Path.cwd()))
    adapter = importlib.import_module(module)
    replay = getattr(adapter, routine)

    def verdict(pair, record):
        value = replay(pair, record)
        if type(value) is not bool:
            raise TypeError("replayer adapter must return a bool")
        return value

    fixture_results = []
    fixture_ids = set()
    for row in rows(args.fixtures):
        name, expected = row["fixture_id"], row["expected"]
        if name in fixture_ids or type(expected) is not bool:
            raise ValueError(f"invalid fixture: {name}")
        fixture_ids.add(name)
        fixture_results.append({
            "fixture_id": name, "expected": expected, "accepted": verdict(row["pair"], row["record"]),
        })
    if {item["expected"] for item in fixture_results} != {True, False}:
        raise ValueError("fixtures must include valid and deliberately invalid records")

    counts = {}
    seen_pairs = set()
    failures = []
    record_conflicts = []
    for row in rows(args.pairs):
        pair_id = row["pair_id"]
        if pair_id in seen_pairs:
            raise ValueError(f"duplicate pair: {pair_id}")
        seen_pairs.add(pair_id)
        consumed, proposed, exhaustive = (
            index(row[field]) for field in ("consumed", "indexed", "exhaustive")
        )
        for key in proposed.keys() | exhaustive.keys() | consumed.keys():
            group = counts.setdefault(key[0], Counter())
            group["indexed"] += key in proposed
            group["exhaustive"] += key in exhaustive
            group["missed_by_index"] += key in exhaustive and key not in proposed
            group["indexed_only"] += key in proposed and key not in exhaustive
            if key in exhaustive and key in proposed and exhaustive[key] != proposed[key]:
                group["different_common_payload"] += 1
                record_conflicts.append({"pair_id": pair_id, "record": key})
            group["consumed"] += key in consumed
            if key in consumed:
                agrees = key in proposed and consumed[key] == proposed[key]
                accepted = verdict(row["pair"], consumed[key])
                group["consumed_differs_from_index"] += not agrees
                group["consumed_replay_rejected"] += not accepted
                if not agrees or not accepted:
                    failures.append({"pair_id": pair_id, "record": key, "agrees": agrees, "accepted": accepted})
    if not seen_pairs or not counts or not any(group["consumed"] for group in counts.values()):
        raise ValueError("export has no consumed records")

    def sha256(path):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    payload = {
        "pairs": len(seen_pairs), "pairs_sha256": sha256(args.pairs),
        "fixtures_sha256": sha256(args.fixtures), "replayer": args.replayer,
        "adapter_file_sha256": sha256(Path(adapter.__file__)),
        "by_relation": {name: dict(group) for name, group in sorted(counts.items())},
        "fixtures": fixture_results, "consumed_failures": failures,
        "indexed_exhaustive_payload_conflicts": record_conflicts,
    }
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
