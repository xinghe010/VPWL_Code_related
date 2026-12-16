import json
import os
import os.path as osp
import pickle
import random
import re
from collections import OrderedDict


def write_json(obj, path, indent=2):
    os.makedirs(osp.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=indent)


def write_jsonl(rows, path):
    os.makedirs(osp.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_pickle(obj, path):
    os.makedirs(osp.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        pickle.dump(obj, handle)


def split_problem_records(records, valid_ratio=0.1, test_ratio=0.1, seed=42):
    rng = random.Random(seed)
    rows = list(records)
    rng.shuffle(rows)
    n = len(rows)
    n_test = max(1, int(round(n * test_ratio))) if n >= 3 else (1 if n >= 2 else 0)
    remain = n - n_test
    n_valid = max(1, int(round(n * valid_ratio))) if remain >= 3 else (1 if remain >= 2 else 0)
    if n_test + n_valid > n:
        overflow = n_test + n_valid - n
        if n_valid >= overflow:
            n_valid -= overflow
        else:
            n_test -= overflow - n_valid
            n_valid = 0
    test = rows[:n_test]
    valid = rows[n_test:n_test + n_valid]
    train = rows[n_test + n_valid:]
    return train, valid, test


def safe_name(text):
    name = re.sub(r"[^A-Za-z0-9_]", "_", str(text))
    name = re.sub(r"_+", "_", name).strip("_")
    if not name:
        name = "x"
    if not re.match(r"^[A-Za-z]", name):
        name = "n_" + name
    return name


def load_statements(path):
    statements = OrderedDict()
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if not line.startswith("fof("):
                continue
            rest = line[4:]
            comma = rest.find(",")
            name = rest[:comma].strip()
            statements[name] = line
    return statements
