import json
import os
import os.path as osp
import pickle
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


MARK_START_SYMBOL = "<a>"
MARK_END_SYMBOL = "</a>"


def safe_name(text):
    name = re.sub(r"[^A-Za-z0-9_]", "_", str(text))
    name = re.sub(r"_+", "_", name).strip("_")
    if not name:
        name = "x"
    if not re.match(r"^[A-Za-z]", name):
        name = "n_" + name
    return name


def write_json(obj, path, indent=2):
    os.makedirs(osp.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=indent, ensure_ascii=False)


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


def load_pickle(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def load_texts(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


@dataclass(frozen=True, order=True)
class Pos:
    line: int
    column: int


@dataclass(frozen=True)
class Context:
    file_path: str
    theorem_full_name: str
    theorem_pos: Pos
    state: str

    def serialize(self) -> str:
        return self.state


@dataclass(frozen=True)
class Premise:
    path: str
    full_name: str
    start: Pos
    end: Pos
    code: str

    def serialize(self) -> str:
        return self.code.replace(f"_root_.{self.full_name}", f"{MARK_START_SYMBOL}{self.full_name}{MARK_END_SYMBOL}")


class Corpus:
    def __init__(self, jsonl_path: str) -> None:
        self.path2premises: Dict[str, List[Premise]] = {}
        self.imports: Dict[str, List[str]] = {}
        self.all_premises: List[Premise] = []

        for line in open(jsonl_path, "r", encoding="utf-8"):
            file_data = json.loads(line)
            path = file_data["path"]
            self.imports[path] = list(file_data.get("imports", []))
            premises = []
            for p in file_data.get("premises", []):
                full_name = p.get("full_name")
                code = p.get("code", "")
                if full_name is None or code == "":
                    continue
                if "user__.n" in full_name:
                    continue
                if full_name.startswith("[") and full_name.endswith("]"):
                    continue
                premise = Premise(
                    path=path,
                    full_name=full_name,
                    start=Pos(*p["start"]),
                    end=Pos(*p["end"]),
                    code=code,
                )
                premises.append(premise)
                self.all_premises.append(premise)
            self.path2premises[path] = premises

        self.import_cache: Dict[str, List[Premise]] = {}

    def get_premises(self, path: str) -> List[Premise]:
        return self.path2premises.get(path, [])

    def _get_imported_premises(self, path: str) -> List[Premise]:
        if path in self.import_cache:
            return self.import_cache[path]
        premises: List[Premise] = []
        visited = set()
        stack = list(self.imports.get(path, []))
        while stack:
            p = stack.pop()
            if p in visited:
                continue
            visited.add(p)
            premises.extend(self.get_premises(p))
            stack.extend(self.imports.get(p, []))
        self.import_cache[path] = premises
        return premises

    def get_accessible_premises(self, path: str, pos: Pos) -> List[Premise]:
        premises = []
        for p in self.get_premises(path):
            if p.end <= pos:
                premises.append(p)
        premises.extend(self._get_imported_premises(path))
        return premises

    def locate_premise(self, path: str, pos: Pos) -> Optional[Premise]:
        for p in self.get_premises(path):
            if p.start <= pos <= p.end:
                return p
        return None


def get_all_pos_premises(annot_tac, corpus: Corpus) -> List[Premise]:
    _, provenances = annot_tac
    all_pos_premises = {}
    for prov in provenances:
        premise = corpus.locate_premise(prov["def_path"], Pos(*prov["def_pos"]))
        if premise is not None:
            all_pos_premises[(premise.path, premise.full_name)] = premise
    return list(all_pos_premises.values())


def load_split(path: str):
    return read_json(path)
