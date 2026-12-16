import argparse
import json
import os.path as osp
import re
from collections import Counter, defaultdict

from .io import load_statements


TOKEN_RE = re.compile(r"[A-Za-z_$][A-Za-z0-9_]*")
STOP_TOKENS = {"fof", "axiom", "conjecture"}


def token_list(formula):
    return [tok for tok in TOKEN_RE.findall(formula) if tok not in STOP_TOKENS]


def token_set(formula):
    return set(token_list(formula))


def load_examples(path):
    with open(path, "r", encoding="utf-8") as handle:
        text = handle.read().strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line]


def jaccard_score(query_tokens, premise_tokens):
    inter = len(query_tokens & premise_tokens)
    union = len(query_tokens | premise_tokens)
    return inter / union if union else 0.0


def build_bm25_stats(statements, examples):
    premise_names = []
    seen = set()
    for example in examples:
        premise = example["prem_name"]
        if premise in seen:
            continue
        seen.add(premise)
        premise_names.append(premise)

    doc_terms = {}
    doc_freq = Counter()
    total_len = 0
    for premise in premise_names:
        terms = token_list(statements[premise])
        counts = Counter(terms)
        doc_terms[premise] = counts
        total_len += sum(counts.values())
        for token in counts:
            doc_freq[token] += 1

    num_docs = len(premise_names)
    avg_len = total_len / max(1, num_docs)
    return {
        "doc_terms": doc_terms,
        "doc_freq": doc_freq,
        "num_docs": num_docs,
        "avg_len": avg_len,
    }


def bm25_score(query_terms, premise_name, stats, *, k1=1.5, b=0.75):
    counts = stats["doc_terms"].get(premise_name, Counter())
    doc_len = sum(counts.values())
    if not counts or not query_terms:
        return 0.0
    score = 0.0
    for token in query_terms:
        tf = counts.get(token, 0)
        if tf <= 0:
            continue
        df = stats["doc_freq"].get(token, 0)
        idf = 1.0 if df == 0 else __import__("math").log(1.0 + (stats["num_docs"] - df + 0.5) / (df + 0.5))
        denom = tf + k1 * (1.0 - b + b * doc_len / max(1e-12, stats["avg_len"]))
        score += idf * tf * (k1 + 1.0) / max(1e-12, denom)
    return score


def main():
    parser = argparse.ArgumentParser(description="Create lexical baseline rankings aligned with a DeepMath split raw file.")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--split", default="test_all")
    parser.add_argument("--method", choices=["jaccard", "bm25"], default="jaccard")
    parser.add_argument("--output_json", required=True)
    args = parser.parse_args()

    statements = load_statements(osp.join(args.data_root, "statements"))
    raw_path = osp.join(args.data_root, args.split, "raw", f"{args.split}.json")
    examples = load_examples(raw_path)
    bm25_stats = build_bm25_stats(statements, examples) if args.method == "bm25" else None
    rankings = defaultdict(list)

    for example in examples:
        problem = example["problem"]
        conjecture = example["conj_name"]
        premise = example["prem_name"]
        if args.method == "bm25":
            query_terms = token_list(statements[conjecture])
            score = bm25_score(query_terms, premise, bm25_stats)
        else:
            score = jaccard_score(token_set(statements[conjecture]), token_set(statements[premise]))
        rankings[problem].append(
            {
                "premise": premise,
                "score": float(score),
                "label": int(example.get("label", 0)),
            }
        )

    payload = {
        "method": args.method,
        "split": args.split,
        "rankings": {
            problem: sorted(items, key=lambda x: x["score"], reverse=True)
            for problem, items in rankings.items()
        },
    }
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"[baseline] method={args.method} split={args.split} wrote {args.output_json} problems={len(payload['rankings'])}")


if __name__ == "__main__":
    main()
