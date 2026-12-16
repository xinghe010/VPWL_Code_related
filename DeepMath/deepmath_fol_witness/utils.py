import json
import os
import pickle
from collections import OrderedDict


class Statements(OrderedDict):
    def __init__(self, path):
        super().__init__()
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                head = line.find("fof(")
                if head < 0:
                    continue
                rest = line[head + 4:]
                comma = rest.find(",")
                name = rest[:comma].strip()
                self[name] = line


def load_pickle(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def save_json(obj, path):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2)
