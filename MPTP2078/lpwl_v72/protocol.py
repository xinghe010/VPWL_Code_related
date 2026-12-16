import hashlib
import json
import os
import pickle


PROFILES = {
    "legacy_v72": {
        "description": "Historical v7_2best split used for reproducibility.",
        "split_sizes": {"train": 55219, "valid": 6902, "test": 6903},
        "class_counts": {
            "train": {"positive": 27663, "negative": 27556},
            "valid": {"positive": 3417, "negative": 3485},
            "test": {"positive": 3432, "negative": 3471},
        },
        "sha256": {
            "train": "63aa73045ca206413a76abf1657002efd8dbdf054f271a1d6fe227c75a7b24f0",
            "valid": "2ed2426fd490c55950831caf43fe23f1b2a6aa7c88240e249c98c198e5b112c2",
            "test": "28f965db4519d9aceeb49fa2865b70ca9ad39d8cc71777e3ec0d98e67fbf8b5d",
            "statements": "4910af47da73556765dd3cf80b9bef805d9ac34d4c1fdc4c4c9266253468a23e",
            "node_dict.pkl": "1e274455d75ca9f1626924ba802a7034e26e23cdac8a12c7c0eac856b280f328",
        },
        "strict_atwgnns_comparable": False,
    },
    "atwgnns_mptp": {
        "description": "ATWGNNS reported MPTP formula/KNN-hard-negative protocol.",
        "split_sizes": {"train": 55251, "valid": 6901, "test": 6902},
        "total_size": 69054,
        "total_positive": 34527,
        "total_negative": 34527,
        "strict_atwgnns_comparable": True,
    },
    "conjecture_disjoint": {
        "description": (
            "Deterministic conjecture-grouped split with a manifest-bound ATP test set."
        ),
        "strict_atwgnns_comparable": False,
        "require_conjecture_disjoint": True,
        "require_split_manifest": True,
    },
    "custom": {
        "description": "Unconstrained data; never label as an ATWGNNS comparison.",
        "strict_atwgnns_comparable": False,
    },
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_split_file(data_root, split):
    candidates = (
        os.path.join(data_root, split, "raw", f"{split}.json"),
        os.path.join(data_root, f"{split}.json"),
    )
    for path in candidates:
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(
        f"cannot find {split}.json; checked: {', '.join(candidates)}"
    )


def load_pairs(path):
    with open(path, "r", encoding="utf-8") as handle:
        text = handle.read().strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list) and (
            not parsed or isinstance(parsed[0], (list, tuple))
        ):
            return parsed
    except json.JSONDecodeError:
        pass
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _split_stats(pairs):
    labels = [int(item[2]) for item in pairs]
    if any(label not in (0, 1) for label in labels):
        raise ValueError("all labels must be binary")
    pair_labels = {}
    duplicate_pairs = 0
    conflicting_pairs = 0
    for conjecture, premise, label in pairs:
        key = (str(conjecture), str(premise))
        label = int(label)
        if key in pair_labels:
            duplicate_pairs += 1
            if pair_labels[key] != label:
                conflicting_pairs += 1
        pair_labels[key] = label
    return {
        "count": len(pairs),
        "positive": int(sum(labels)),
        "negative": int(len(labels) - sum(labels)),
        "positive_rate": float(sum(labels) / max(1, len(labels))),
        "unique_conjectures": len({str(item[0]) for item in pairs}),
        "unique_premises": len({str(item[1]) for item in pairs}),
        "unique_pairs": len(pair_labels),
        "duplicate_pairs": duplicate_pairs,
        "conflicting_label_pairs": conflicting_pairs,
    }


def _load_provenance_manifest(path):
    if not path:
        return None
    with open(path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest.get("sha256"), dict):
        raise ValueError("provenance manifest must contain a sha256 object")
    return manifest


def _node_dict_report(path):
    with open(path, "rb") as handle:
        node_dict = pickle.load(handle)
    index_zero_tokens = sorted(
        str(token) for token, index in node_dict.items() if int(index) == 0
    )
    return {
        "vocab_size": len(node_dict),
        "index_zero_tokens": index_zero_tokens,
        "var_token_present": "VAR" in node_dict,
        "var_token_index": int(node_dict["VAR"]) if "VAR" in node_dict else None,
        "historical_variable_policy": "node_dict.get(node.name, 0)",
        "atwgnns_aligned_variable_policy": (
            "map variable node embeddings to node_dict['VAR']; keep logical names "
            "unchanged for unification"
        ),
    }


def audit_data(data_root, profile="legacy_v72", provenance_manifest=""):
    if profile not in PROFILES:
        raise ValueError(f"unknown protocol profile: {profile}")
    data_root = os.path.abspath(data_root)
    split_paths = {
        split: resolve_split_file(data_root, split)
        for split in ("train", "valid", "test")
    }
    pairs = {split: load_pairs(path) for split, path in split_paths.items()}
    split_stats = {split: _split_stats(items) for split, items in pairs.items()}

    statements_path = os.path.join(data_root, "statements")
    node_dict_path = os.path.join(data_root, "node_dict.pkl")
    if not os.path.isfile(statements_path):
        raise FileNotFoundError(statements_path)
    if not os.path.isfile(node_dict_path):
        raise FileNotFoundError(node_dict_path)

    hashes = {
        split: sha256_file(path) for split, path in split_paths.items()
    }
    hashes["statements"] = sha256_file(statements_path)
    hashes["node_dict.pkl"] = sha256_file(node_dict_path)

    exact_pair_sets = {
        split: {(str(x[0]), str(x[1]), int(x[2])) for x in items}
        for split, items in pairs.items()
    }
    conjecture_sets = {
        split: {str(x[0]) for x in items} for split, items in pairs.items()
    }
    overlap = {}
    for left, right in (("train", "valid"), ("train", "test"), ("valid", "test")):
        overlap[f"{left}_{right}"] = {
            "exact_labeled_pairs": len(exact_pair_sets[left] & exact_pair_sets[right]),
            "conjectures": len(conjecture_sets[left] & conjecture_sets[right]),
        }

    expected = PROFILES[profile]
    checks = {}
    for split, expected_size in expected.get("split_sizes", {}).items():
        checks[f"{split}_size"] = split_stats[split]["count"] == expected_size
    for split, expected_counts in expected.get("class_counts", {}).items():
        checks[f"{split}_positive"] = (
            split_stats[split]["positive"] == expected_counts["positive"]
        )
        checks[f"{split}_negative"] = (
            split_stats[split]["negative"] == expected_counts["negative"]
        )
    for name, expected_hash in expected.get("sha256", {}).items():
        checks[f"sha256_{name}"] = hashes[name] == expected_hash

    total = sum(item["count"] for item in split_stats.values())
    total_positive = sum(item["positive"] for item in split_stats.values())
    total_negative = sum(item["negative"] for item in split_stats.values())
    if "total_size" in expected:
        checks["total_size"] = total == expected["total_size"]
    if "total_positive" in expected:
        checks["total_positive"] = total_positive == expected["total_positive"]
    if "total_negative" in expected:
        checks["total_negative"] = total_negative == expected["total_negative"]
    checks["no_conflicting_labels"] = all(
        item["conflicting_label_pairs"] == 0 for item in split_stats.values()
    )
    checks["no_cross_split_exact_pair_overlap"] = all(
        item["exact_labeled_pairs"] == 0 for item in overlap.values()
    )

    split_manifest_path = os.path.join(
        data_root, "conjecture_disjoint_manifest.json"
    )
    split_manifest = None
    if expected.get("require_conjecture_disjoint"):
        checks["no_cross_split_conjecture_overlap"] = all(
            item["conjectures"] == 0 for item in overlap.values()
        )
    if expected.get("require_split_manifest"):
        checks["conjecture_disjoint_manifest_present"] = os.path.isfile(
            split_manifest_path
        )
        if checks["conjecture_disjoint_manifest_present"]:
            with open(split_manifest_path, "r", encoding="utf-8") as handle:
                split_manifest = json.load(handle)
            manifest_hashes = split_manifest.get("output_sha256", {})
            for name in ("train", "valid", "test", "statements", "node_dict.pkl"):
                checks[f"manifest_sha256_{name}"] = (
                    manifest_hashes.get(name) == hashes[name]
                )
            manifest_conjectures = split_manifest.get("split_conjectures", {})
            for split in ("train", "valid", "test"):
                checks[f"manifest_{split}_conjectures"] = (
                    set(map(str, manifest_conjectures.get(split, [])))
                    == conjecture_sets[split]
                )
            atp_ids = set(
                map(
                    str,
                    split_manifest.get("atp_test_problems", {}).get("ids", []),
                )
            )
            checks["manifest_atp_test_equals_classification_test"] = (
                atp_ids == conjecture_sets["test"]
            )

    provenance = _load_provenance_manifest(provenance_manifest)
    provenance_checks = {}
    if provenance is not None:
        for name, expected_hash in provenance["sha256"].items():
            provenance_checks[name] = hashes.get(name) == expected_hash.lower()
    provenance_verified = bool(provenance_checks) and all(provenance_checks.values())

    structural_match = all(checks.values()) if checks else True
    strict_atwgnns_comparable = bool(
        profile == "atwgnns_mptp" and structural_match and provenance_verified
    )
    cache_material = "|".join(hashes[split] for split in ("train", "valid", "test"))
    cache_tag = "lpwl_v72_" + hashlib.sha256(
        cache_material.encode("ascii")
    ).hexdigest()[:12]

    return {
        "profile": profile,
        "profile_description": expected["description"],
        "data_root": data_root,
        "representation": "MPTP first-order formulas (no clausification)",
        "negative_sampling": (
            "KNN hard negatives per ATWGNNS paper; provenance must be supplied"
            if profile == "atwgnns_mptp"
            else (
                "unchanged source pairs regrouped by conjecture; no resampling"
                if profile == "conjecture_disjoint"
                else "historical split; not verified as the ATWGNNS release"
            )
        ),
        "split_paths": split_paths,
        "split_stats": split_stats,
        "total": {
            "count": total,
            "positive": total_positive,
            "negative": total_negative,
        },
        "cross_split_overlap": overlap,
        "sha256": hashes,
        "node_dict": _node_dict_report(node_dict_path),
        "checks": checks,
        "structural_match": structural_match,
        "provenance_manifest": os.path.abspath(provenance_manifest) if provenance_manifest else "",
        "provenance_checks": provenance_checks,
        "provenance_verified": provenance_verified,
        "strict_atwgnns_comparable": strict_atwgnns_comparable,
        "cache_tag": cache_tag,
        "conjecture_disjoint_manifest": (
            os.path.abspath(split_manifest_path) if split_manifest is not None else ""
        ),
        "conjecture_disjoint_manifest_sha256": (
            sha256_file(split_manifest_path) if split_manifest is not None else ""
        ),
    }


def enforce_audit(audit, require_atwgnns_provenance=False):
    failed = [name for name, passed in audit["checks"].items() if not passed]
    if failed:
        raise RuntimeError(
            "protocol audit failed: " + ", ".join(failed)
        )
    if require_atwgnns_provenance and not audit["strict_atwgnns_comparable"]:
        raise RuntimeError(
            "strict ATWGNNS comparability requires the atwgnns_mptp profile "
            "and a matching provenance manifest from the official v1.0.0 release"
        )


def source_hashes(package_dir):
    names = (
        "formula_parser.py",
        "graph.py",
        "unification_feature.py",
        "model.py",
        "dataset.py",
        "trainer.py",
        "main.py",
        "metrics.py",
        "protocol.py",
    )
    return {
        name: sha256_file(os.path.join(package_dir, name)) for name in names
    }
