import argparse
import json
import os
import os.path as osp
import re

from .io import load_statements


TOKEN_RE = re.compile(r"[A-Za-z_$][A-Za-z0-9_]*")
STOP = {"fof", "axiom", "conjecture", "negated_conjecture"}


def _tokens(text):
    return {token for token in TOKEN_RE.findall(text) if token not in STOP}


def main():
    parser = argparse.ArgumentParser(
        description="Stream Jaccard reranking of a fixed candidate JSONL."
    )
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--candidates_jsonl", required=True)
    parser.add_argument("--output_jsonl", required=True)
    args = parser.parse_args()
    statements = load_statements(osp.join(args.data_root, "statements"))
    token_cache = {}

    def tokens(name):
        if name not in token_cache:
            token_cache[name] = _tokens(statements[name])
        return token_cache[name]

    partial = args.output_jsonl + ".partial"
    os.makedirs(osp.dirname(args.output_jsonl), exist_ok=True)
    count = 0
    with open(args.candidates_jsonl, "r", encoding="utf-8") as source, open(
        partial, "w", encoding="utf-8"
    ) as output:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            query = tokens(record["conjecture"])
            items = []
            for item in record["items"]:
                premise = tokens(item["premise"])
                union = query | premise
                score = len(query & premise) / len(union) if union else 0.0
                items.append({**item, "score": score})
            record["items"] = sorted(
                items,
                key=lambda item: (-item["score"], item["premise"]),
            )
            record["method"] = "jaccard"
            output.write(json.dumps(record) + "\n")
            count += 1
            if count % 100 == 0:
                print(f"[jaccard-rerank] problems={count}", flush=True)
    os.replace(partial, args.output_jsonl)
    print(f"[jaccard-rerank] wrote {args.output_jsonl}")


if __name__ == "__main__":
    main()
