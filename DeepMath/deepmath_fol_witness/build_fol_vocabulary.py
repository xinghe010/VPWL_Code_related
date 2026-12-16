"""Build a deterministic vocabulary over the original FOL statement corpus."""

import argparse
import json
import os
import os.path as osp
import pickle
import re

from .io import load_statements
from .provenance import sha256_file, stable_json_sha256


FOL_TOKEN_RE = re.compile(
    r"<=>|=>|!=|\$true|\$false|[!?~&|=]|[A-Za-z][A-Za-z0-9_]*|[0-9]+"
)
TOKENIZER_SPEC = {
    "name": "fol_graph_node_symbol_v1",
    "regex": FOL_TOKEN_RE.pattern,
    "scope": "annotated FOF formula body only",
    "ordering": "preserve base IDs, append missing symbols lexicographically",
}


def split_annotated(statement):
    """Split one normalized FOF/CNF wrapper without corpus preparation."""
    text = re.sub(r"\s+", " ", statement.strip())
    if not text.endswith("."):
        text += "."
    lower = text.lower()
    if lower.startswith("fof("):
        kind = "fof"
    elif lower.startswith("cnf("):
        kind = "cnf"
    else:
        raise ValueError(
            f"not a supported annotated statement: {text[:80]}"
        )
    inner = text[text.find("(") + 1 : -2].strip()
    first = inner.find(",")
    second = inner.find(",", first + 1)
    if first < 0 or second < 0:
        raise ValueError(f"malformed annotated statement: {text[:80]}")
    return (
        kind,
        inner[:first].strip(),
        inner[first + 1 : second].strip(),
        inner[second + 1 :].strip(),
    )


def formula_symbols(statement):
    kind, _, _, body = split_annotated(statement)
    if kind != "fof":
        raise ValueError(f"direct-FOL vocabulary requires FOF, got {kind}")
    return set(FOL_TOKEN_RE.findall(body))


def extend_vocabulary(base_vocabulary, statements):
    values = list(base_vocabulary.values())
    if len(values) != len(set(values)) or sorted(values) != list(range(len(values))):
        raise ValueError("base vocabulary IDs must be unique and contiguous from zero")
    symbols = set()
    for statement in statements.values():
        symbols.update(formula_symbols(statement))
    vocabulary = dict(base_vocabulary)
    for symbol in sorted(symbols - set(vocabulary)):
        vocabulary[symbol] = len(vocabulary)
    return vocabulary, symbols


def _atomic_pickle(payload, path):
    os.makedirs(osp.dirname(path), exist_ok=True)
    temporary = path + ".partial"
    with open(temporary, "wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary, path)


def _write_json(payload, path):
    os.makedirs(osp.dirname(path), exist_ok=True)
    temporary = path + ".partial"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(
        description="Extend the training vocabulary over original Mizar40 FOL."
    )
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--base_node_dict", default="node_dict.pkl")
    parser.add_argument("--statements_file", default="statements_all")
    parser.add_argument("--output_node_dict", default="node_dict_fol.pkl")
    parser.add_argument(
        "--manifest", default="metadata/fol_vocabulary_manifest.json"
    )
    parser.add_argument("--reuse_if_valid", action="store_true")
    args = parser.parse_args()

    base_path = osp.abspath(osp.join(args.data_root, args.base_node_dict))
    statements_path = osp.abspath(
        osp.join(args.data_root, args.statements_file)
    )
    output_path = osp.abspath(
        osp.join(args.data_root, args.output_node_dict)
    )
    manifest_path = osp.abspath(osp.join(args.data_root, args.manifest))
    for path in (base_path, statements_path):
        if not osp.isfile(path):
            raise FileNotFoundError(path)

    contract = {
        "schema_version": 1,
        "stage": "direct_fol_vocabulary",
        "tokenizer": TOKENIZER_SPEC,
        "input_sha256": {
            "base_node_dict": sha256_file(base_path),
            "statements": sha256_file(statements_path),
        },
        "source_sha256": sha256_file(__file__),
    }
    contract_hash = stable_json_sha256(contract)
    if args.reuse_if_valid and osp.isfile(output_path) and osp.isfile(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as handle:
            existing = json.load(handle)
        if (
            existing.get("contract") == contract
            and existing.get("contract_sha256") == contract_hash
            and existing.get("output_sha256") == sha256_file(output_path)
        ):
            print(f"[fol-vocab] verified existing output={output_path}")
            return

    with open(base_path, "rb") as handle:
        base_vocabulary = pickle.load(handle)
    statements = load_statements(statements_path)
    vocabulary, symbols = extend_vocabulary(base_vocabulary, statements)
    _atomic_pickle(vocabulary, output_path)
    manifest = {
        "protocol": "direct_fol_vocabulary_v1",
        "contract": contract,
        "contract_sha256": contract_hash,
        "statement_count": len(statements),
        "base_vocab_size": len(base_vocabulary),
        "formula_symbol_count": len(symbols),
        "output_vocab_size": len(vocabulary),
        "added_symbols": len(vocabulary) - len(base_vocabulary),
        "base_ids_preserved": all(
            vocabulary.get(token) == index
            for token, index in base_vocabulary.items()
        ),
        "unknown_policy": "symbols outside the audited FOL corpus map to <UNK>",
        "output_node_dict": output_path,
        "output_sha256": sha256_file(output_path),
    }
    _write_json(manifest, manifest_path)
    print(
        f"[fol-vocab] statements={len(statements)} base={len(base_vocabulary)} "
        f"output={len(vocabulary)} added={manifest['added_symbols']}"
    )


if __name__ == "__main__":
    main()
