import argparse
import hashlib
import json
import os
import os.path as osp
import shutil

from .io import load_statements, read_jsonl, write_json


def _sha256(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _find_mizar40(dataset_dir):
    candidates = [
        dataset_dir,
        osp.join(dataset_dir, "mizar40"),
        osp.join(osp.dirname(dataset_dir), "mizar40"),
    ]
    for candidate in candidates:
        if (
            osp.isfile(osp.join(candidate, "seq"))
            and osp.isfile(osp.join(candidate, "statements"))
        ):
            return osp.abspath(candidate)
    raise ValueError(
        "Could not locate mizar40/seq and mizar40/statements under or next "
        f"to {dataset_dir}"
    )


def _atomic_copy(source, destination):
    os.makedirs(osp.dirname(destination), exist_ok=True)
    temporary = destination + ".partial"
    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Copy the official Mizar40 statement corpus and chronology needed "
            "for leakage-free DeepMath retrieval."
        )
    )
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--statements_output", default="statements_all")
    parser.add_argument("--chronology_output", default="chronology_seq")
    parser.add_argument(
        "--problem_metadata", default="metadata/problems.jsonl"
    )
    parser.add_argument(
        "--manifest", default="metadata/chronology_manifest.json"
    )
    args = parser.parse_args()

    mizar40_dir = _find_mizar40(args.dataset_dir)
    source_statements = osp.join(mizar40_dir, "statements")
    source_seq = osp.join(mizar40_dir, "seq")
    output_statements = osp.join(args.data_root, args.statements_output)
    output_seq = osp.join(args.data_root, args.chronology_output)

    _atomic_copy(source_statements, output_statements)
    _atomic_copy(source_seq, output_seq)

    statements = load_statements(output_statements)
    with open(output_seq, "r", encoding="utf-8") as handle:
        chronology = [line.strip() for line in handle if line.strip()]
    if len(chronology) != len(set(chronology)):
        raise ValueError("mizar40/seq contains duplicate names")
    missing_from_statements = [
        name for name in chronology if name not in statements
    ]
    if missing_from_statements:
        raise ValueError(
            f"{len(missing_from_statements)} chronological names are absent "
            f"from statements; first={missing_from_statements[:5]}"
        )

    records = read_jsonl(osp.join(args.data_root, args.problem_metadata))
    positions = {name: index for index, name in enumerate(chronology)}
    missing_theorems = []
    non_prior_positives = []
    for record in records:
        theorem = record.get("theorem_name", record["problem"])
        if theorem not in positions:
            missing_theorems.append(theorem)
            continue
        theorem_position = positions[theorem]
        for premise in record["positive_premises"]:
            if premise not in positions or positions[premise] >= theorem_position:
                non_prior_positives.append(
                    {
                        "problem": record["problem"],
                        "theorem": theorem,
                        "premise": premise,
                    }
                )
    if missing_theorems:
        raise ValueError(
            f"{len(missing_theorems)} DeepMath theorems are absent from seq; "
            f"first={missing_theorems[:5]}"
        )
    if non_prior_positives:
        raise ValueError(
            f"found {len(non_prior_positives)} proof premises that are not "
            f"chronologically prior; first={non_prior_positives[:3]}"
        )

    manifest = {
        "protocol": "official_mizar40_chronological_prefix",
        "dataset_dir": osp.abspath(args.dataset_dir),
        "mizar40_dir": mizar40_dir,
        "source": {
            "statements": source_statements,
            "seq": source_seq,
        },
        "outputs": {
            "statements": output_statements,
            "chronology": output_seq,
        },
        "counts": {
            "statement_lines_parsed": len(statements),
            "chronology_entries": len(chronology),
            "deepmath_problems_checked": len(records),
        },
        "sha256": {
            "statements": _sha256(output_statements),
            "chronology": _sha256(output_seq),
        },
        "checks": {
            "unique_chronology_names": True,
            "all_chronology_names_have_statements": True,
            "all_deepmath_theorems_in_chronology": True,
            "all_positive_premises_are_prior": True,
        },
    }
    manifest_path = osp.join(args.data_root, args.manifest)
    write_json(manifest, manifest_path)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
