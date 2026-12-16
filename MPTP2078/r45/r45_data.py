"""Read the frozen, ordered MPTP split with the original parser."""
from functools import lru_cache
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lpwl_v72.graph import Graph
from lpwl_v72.formula_parser import fof_formula_transformer


class Corpus:
    def __init__(self, root):
        self.root = Path(root)
        self.statements = {}
        for line in (self.root / "statements").read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                key = line.split(",", 1)[0].split("(", 1)[1].strip()
                if key in self.statements:
                    raise ValueError(f"Duplicate statement {key}")
                self.statements[key] = line.strip()

    def rows(self, split):
        file = self.root / split / "raw" / (split + ".json")
        return [json.loads(line) for line in file.read_text(encoding="utf-8-sig").splitlines() if line.strip()]

    @lru_cache(maxsize=5000)
    def graph(self, name):
        return Graph(fof_formula_transformer(self.statements[name]), rename=False).graph
