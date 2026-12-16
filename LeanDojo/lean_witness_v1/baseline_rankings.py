import argparse
import json
import math
import os.path as osp
import re
from collections import Counter, defaultdict

from .io import load_texts


TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_'.]*|\u2115|\u2124|\u211a|\u211d")


def token_list(text):
    return TOKEN_RE.findall(text)


def token_set(text):
    return set(token_list(text))


def load_examples(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def jaccard_score(query_tokens, premise_tokens):
    inter = len(query_tokens & premise_tokens)
    union = len(query_tokens | premise_tokens)
    return inter / union if union else 0.0


def build_bm25_stats(texts, examples):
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
        terms = token_list(texts[premise])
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
        idf = math.log(1.0 + (stats["num_docs"] - df + 0.5) / (df + 0.5))
        denom = tf + k1 * (1.0 - b + b * doc_len / max(1e-12, stats["avg_len"]))
        score += idf * tf * (k1 + 1.0) / max(1e-12, denom)
    return score


def main():
    parser = argparse.ArgumentParser(description="Create lexical baseline rankings aligned with LeanDojo split raw file.")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--method", choices=["jaccard", "bm25"], default="jaccard")
    parser.add_argument("--output_json", required=True)
    args = parser.parse_args()

    texts = load_texts(osp.join(args.data_root, "texts.json"))
    raw_path = osp.join(args.data_root, args.split, "raw", f"{args.split}.json")
    examples = load_examples(raw_path)
    bm25_stats = build_bm25_stats(texts, examples) if args.method == "bm25" else None
    rankings = defaultdict(list)

    for example in examples:
        problem = example["problem"]
        state_name = example["state_name"]
        premise = example["prem_name"]
        if args.method == "bm25":
            score = bm25_score(token_list(texts[state_name]), premise, bm25_stats)
        else:
            score = jaccard_score(token_set(texts[state_name]), token_set(texts[premise]))
        rankings[problem].append(
            {
                "premise": premise,
                "score": float(score),
                "label": int(example.get("label", 0)),
                "state_name": state_name,
                "theorem_full_name": example["theorem_full_name"],
                "premise_full_name": example["premise_full_name"],
            }
        )

    payload = {
        "method": args.method,
        "split": args.split,
        "rankings": {problem: sorted(items, key=lambda x: x["score"], reverse=True) for problem, items in rankings.items()},
    }
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    print(f"[baseline] method={args.method} split={args.split} groups={len(payload['rankings'])}")


if __name__ == "__main__":
    main()
