import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lpwl_v72.protocol import load_pairs, resolve_split_file, sha256_file


SCHEMA_VERSION = 1
SPLITS = ("train", "valid", "test")


def _load_problem_ids(path):
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError("ATP test problem list is empty")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(payload, dict):
        payload = list(payload)
    if not isinstance(payload, list):
        raise ValueError("ATP test problem list must be a JSON list or JSONL")
    problem_ids = [str(item) for item in payload]
    if len(problem_ids) != len(set(problem_ids)):
        raise ValueError("ATP test problem list contains duplicates")
    return problem_ids


def _normalize_pair(item):
    if not isinstance(item, (list, tuple)) or len(item) != 3:
        raise ValueError(f"invalid pair record: {item!r}")
    conjecture, premise, label = str(item[0]), str(item[1]), int(item[2])
    if label not in (0, 1):
        raise ValueError(f"non-binary label for {(conjecture, premise)}: {label}")
    return [conjecture, premise, label]


def load_source_pairs(source_data_root):
    source_data_root = Path(source_data_root)
    split_paths = {
        split: Path(resolve_split_file(str(source_data_root), split))
        for split in SPLITS
    }
    rows = []
    pair_labels = {}
    source_counts = {}
    for split in SPLITS:
        current = [_normalize_pair(item) for item in load_pairs(split_paths[split])]
        source_counts[split] = len(current)
        for conjecture, premise, label in current:
            key = (conjecture, premise)
            if key in pair_labels:
                previous = pair_labels[key]
                qualifier = "conflicting" if previous != label else "duplicate"
                raise ValueError(
                    f"{qualifier} source pair across the original splits: {key}"
                )
            pair_labels[key] = label
            rows.append([conjecture, premise, label])
    return rows, split_paths, source_counts


def _candidate_score(valid_groups, grouped, valid_fraction):
    total_pairs = sum(len(rows) for rows in grouped.values())
    total_positive = sum(row[2] for rows in grouped.values() for row in rows)
    valid_pairs = sum(len(grouped[name]) for name in valid_groups)
    valid_positive = sum(
        row[2] for name in valid_groups for row in grouped[name]
    )
    if valid_pairs == 0 or valid_pairs == total_pairs:
        return float("inf")
    overall_rate = total_positive / total_pairs
    valid_rate = valid_positive / valid_pairs
    pair_fraction = valid_pairs / total_pairs
    group_fraction = len(valid_groups) / len(grouped)
    return (
        abs(pair_fraction - valid_fraction) / max(valid_fraction, 1e-9)
        + 0.5 * abs(valid_rate - overall_rate) / max(overall_rate, 1e-9)
        + 0.25 * abs(group_fraction - valid_fraction) / max(valid_fraction, 1e-9)
    )


def choose_validation_groups(grouped, valid_fraction, seed, search_trials):
    if not 0.0 < valid_fraction < 1.0:
        raise ValueError("valid_fraction must be between zero and one")
    if len(grouped) < 2:
        raise ValueError("at least two non-test conjectures are required")
    if search_trials <= 0:
        raise ValueError("search_trials must be positive")

    names = sorted(grouped)
    target_pairs = round(sum(len(grouped[name]) for name in names) * valid_fraction)
    rng = random.Random(seed)
    best_groups = None
    best_key = None
    for trial in range(search_trials):
        order = names.copy()
        rng.shuffle(order)
        selected = []
        selected_pairs = 0
        for name in order:
            size = len(grouped[name])
            without_error = abs(selected_pairs - target_pairs)
            with_error = abs(selected_pairs + size - target_pairs)
            if not selected or with_error <= without_error:
                selected.append(name)
                selected_pairs += size
            elif selected_pairs >= target_pairs:
                break
        selected_set = frozenset(selected)
        score = _candidate_score(selected_set, grouped, valid_fraction)
        key = (score, tuple(sorted(selected_set)), trial)
        if best_key is None or key < best_key:
            best_key = key
            best_groups = selected_set

    if not best_groups or len(best_groups) == len(grouped):
        raise RuntimeError("failed to construct a non-empty grouped validation split")
    return set(best_groups)


def _serialize_rows(rows):
    ordered = sorted(rows, key=lambda item: (item[0], item[1], item[2]))
    return "".join(
        json.dumps(item, ensure_ascii=True, separators=(",", ":")) + "\n"
        for item in ordered
    )


def _sha256_bytes(payload):
    return hashlib.sha256(payload).hexdigest()


def _stats(rows):
    positives = sum(row[2] for row in rows)
    conjectures = {row[0] for row in rows}
    return {
        "pairs": len(rows),
        "positive": positives,
        "negative": len(rows) - positives,
        "positive_rate": positives / len(rows) if rows else 0.0,
        "conjectures": len(conjectures),
        "premises": len({row[1] for row in rows}),
    }


def _atomic_write_bytes(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _atomic_copy(source, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(
        prefix=destination.name + ".", suffix=".tmp", dir=str(destination.parent)
    )
    os.close(descriptor)
    try:
        shutil.copyfile(source, temp_name)
        os.replace(temp_name, destination)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _validate_split_rows(split_rows, atp_test_ids):
    conjecture_sets = {
        split: {row[0] for row in rows} for split, rows in split_rows.items()
    }
    for left, right in (("train", "valid"), ("train", "test"), ("valid", "test")):
        overlap = conjecture_sets[left] & conjecture_sets[right]
        if overlap:
            raise RuntimeError(
                f"conjecture leakage between {left} and {right}: {sorted(overlap)[:5]}"
            )
    if conjecture_sets["test"] != set(atp_test_ids):
        raise RuntimeError("classification test conjectures do not equal ATP test IDs")
    for split, rows in split_rows.items():
        if not rows:
            raise RuntimeError(f"{split} split is empty")
        labels = {row[2] for row in rows}
        if labels != {0, 1}:
            raise RuntimeError(f"{split} split does not contain both binary classes")
    return conjecture_sets


def build_split(
    source_data_root,
    output_data_root,
    atp_test_problems,
    valid_fraction=0.1,
    seed=42,
    search_trials=2048,
    force=False,
):
    source_data_root = Path(source_data_root).resolve()
    output_data_root = Path(output_data_root).resolve()
    if source_data_root == output_data_root:
        raise ValueError("output_data_root must differ from source_data_root")
    for required in ("statements", "node_dict.pkl"):
        if not (source_data_root / required).is_file():
            raise FileNotFoundError(source_data_root / required)

    rows, source_paths, source_counts = load_source_pairs(source_data_root)
    atp_test_ids = _load_problem_ids(atp_test_problems)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[0]].append(row)
    missing_test = sorted(set(atp_test_ids) - set(grouped))
    if missing_test:
        raise RuntimeError(
            f"{len(missing_test)} ATP test conjectures have no classification pairs: "
            f"{missing_test[:10]}"
        )

    test_set = set(atp_test_ids)
    remaining = {name: values for name, values in grouped.items() if name not in test_set}
    valid_set = choose_validation_groups(
        remaining,
        valid_fraction=valid_fraction,
        seed=seed,
        search_trials=search_trials,
    )
    split_rows = {"train": [], "valid": [], "test": []}
    for conjecture, values in grouped.items():
        if conjecture in test_set:
            split = "test"
        elif conjecture in valid_set:
            split = "valid"
        else:
            split = "train"
        split_rows[split].extend(values)
    conjecture_sets = _validate_split_rows(split_rows, atp_test_ids)

    serialized = {
        split: _serialize_rows(split_rows[split]).encode("utf-8") for split in SPLITS
    }
    output_hashes = {
        split: _sha256_bytes(serialized[split]) for split in SPLITS
    }
    output_hashes.update(
        {
            "statements": sha256_file(source_data_root / "statements"),
            "node_dict.pkl": sha256_file(source_data_root / "node_dict.pkl"),
        }
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "protocol": "conjecture_disjoint",
        "representation": "original MPTP FOL formulas; no clausification",
        "vocabulary_scope": (
            "fixed source-corpus statement dictionary and symbol vocabulary; "
            "test pairs, graphs, labels, and proof feedback are not used for training"
        ),
        "method_change": False,
        "source_data_root": str(source_data_root),
        "source_split_paths": {
            split: str(source_paths[split].resolve()) for split in SPLITS
        },
        "source_split_sha256": {
            split: sha256_file(source_paths[split]) for split in SPLITS
        },
        "source_split_pair_counts": source_counts,
        "configuration": {
            "group_key": "conjecture",
            "validation_fraction_of_non_test_pairs": float(valid_fraction),
            "split_seed": int(seed),
            "search_trials": int(search_trials),
            "test_assignment": "exact ATP test problem list",
        },
        "atp_test_problems": {
            "source_path": str(Path(atp_test_problems).resolve()),
            "sha256": sha256_file(atp_test_problems),
            "count": len(atp_test_ids),
            "ids": atp_test_ids,
        },
        "split_stats": {split: _stats(split_rows[split]) for split in SPLITS},
        "split_conjectures": {
            split: sorted(conjecture_sets[split]) for split in SPLITS
        },
        "cross_split_conjecture_overlap": {
            "train_valid": 0,
            "train_test": 0,
            "valid_test": 0,
        },
        "output_sha256": output_hashes,
    }

    manifest_path = output_data_root / "conjecture_disjoint_manifest.json"
    if manifest_path.is_file() and not force:
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous != manifest:
            raise RuntimeError(
                "existing conjecture-disjoint data uses a different source or split "
                "configuration; choose a new OUTPUT_ROOT or pass --force"
            )
        for split in SPLITS:
            path = output_data_root / split / "raw" / f"{split}.json"
            if not path.is_file() or sha256_file(path) != output_hashes[split]:
                raise RuntimeError(f"existing split file failed its manifest hash: {path}")
        for name in ("statements", "node_dict.pkl"):
            path = output_data_root / name
            if not path.is_file() or sha256_file(path) != output_hashes[name]:
                raise RuntimeError(f"existing data asset failed its manifest hash: {path}")
        print(f"[resume] verified existing grouped split: {output_data_root}", flush=True)
        return manifest

    if output_data_root.exists() and any(output_data_root.iterdir()) and not force:
        raise RuntimeError(
            "output data root is non-empty and has no matching manifest; choose a new path"
        )
    for split in SPLITS:
        path = output_data_root / split / "raw" / f"{split}.json"
        _atomic_write_bytes(path, serialized[split])
    _atomic_copy(source_data_root / "statements", output_data_root / "statements")
    _atomic_copy(source_data_root / "node_dict.pkl", output_data_root / "node_dict.pkl")
    _atomic_write_bytes(
        manifest_path,
        (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    print(json.dumps(manifest["split_stats"], indent=2), flush=True)
    print(f"[done] conjecture-disjoint data: {output_data_root}", flush=True)
    return manifest


def build_parser():
    parser = argparse.ArgumentParser(
        description="Build a deterministic conjecture-disjoint MPTP2078 split."
    )
    parser.add_argument("--source-data-root", required=True)
    parser.add_argument("--output-data-root", required=True)
    parser.add_argument("--atp-test-problems", required=True)
    parser.add_argument("--valid-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--search-trials", type=int, default=2048)
    parser.add_argument("--force", action="store_true")
    return parser


def main():
    args = build_parser().parse_args()
    build_split(
        source_data_root=args.source_data_root,
        output_data_root=args.output_data_root,
        atp_test_problems=args.atp_test_problems,
        valid_fraction=args.valid_fraction,
        seed=args.seed,
        search_trials=args.search_trials,
        force=args.force,
    )


if __name__ == "__main__":
    main()
