import hashlib
import json
import math
import os
import random
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FROZEN_METHOD_FILES = (
    "model.py",
    "graph.py",
    "unification_feature.py",
    "formula_parser.py",
)


def load_json_or_jsonl(path):
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        return []
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def atomic_write_json(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def hash_payload(payload):
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_frozen_method(project_root=PROJECT_ROOT):
    project_root = Path(project_root)
    expected = json.loads(
        (project_root / "FROZEN_METHOD_SHA256.json").read_text(encoding="utf-8")
    )
    actual = {
        name: sha256_file(project_root / "lpwl_v72" / name)
        for name in FROZEN_METHOD_FILES
    }
    mismatches = [name for name in FROZEN_METHOD_FILES if actual[name] != expected[name]]
    if mismatches:
        raise RuntimeError(
            "frozen LPWL method contract failed for: " + ", ".join(mismatches)
        )
    return actual


def set_seed(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def wilson_interval(successes, total, z=1.959963984540054):
    if total <= 0:
        return 0.0, 0.0
    proportion = successes / total
    denominator = 1.0 + (z * z / total)
    center = (proportion + z * z / (2.0 * total)) / denominator
    radius = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return max(0.0, center - radius), min(1.0, center + radius)


def parse_k_values(values):
    parsed = tuple(int(value) for value in values)
    if not parsed or any(value <= 0 for value in parsed):
        raise ValueError("K values must be positive integers")
    if tuple(sorted(set(parsed))) != parsed:
        raise ValueError("K values must be unique and strictly increasing")
    return parsed
