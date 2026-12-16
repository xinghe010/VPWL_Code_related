import argparse
import os
import os.path as osp
import random
import re
from collections import Counter

from .graph import Graph
from .io import (
    Context,
    Corpus,
    Pos,
    get_all_pos_premises,
    load_split,
    safe_name,
    save_pickle,
    write_json,
)


def text_tokens(text):
    return set(re.findall(r"[A-Za-z_][A-Za-z0-9_'.]*|\u2115|\u2124|\u211a|\u211d", text))


def lexical_score(state_text, premise_text):
    st = text_tokens(state_text)
    pt = text_tokens(premise_text)
    inter = len(st & pt)
    union = len(st | pt)
    return inter / union if union else 0.0


def add_vocab_from_text(node_dict, text, kind, cache):
    key = (kind, text)
    if key not in cache:
        graph = Graph(text, kind=kind).graph
        cache[key] = sorted({node.name for node in graph})
    for name in cache[key]:
        if name not in node_dict:
            node_dict[name] = len(node_dict)


def build_train_examples(
    theorem, tactic_idx, context, pos_premises, corpus, *,
    texts, group_id, num_negatives, num_in_file_negatives, positive_weight, rng
):
    examples = []
    state_name = safe_name(f"state__{theorem['file_path']}__{theorem['full_name']}__{tactic_idx}")
    texts[state_name] = context.serialize()

    for pos_premise in pos_premises:
        pos_name = safe_name(f"prem__{pos_premise.path}__{pos_premise.full_name}")
        texts[pos_name] = pos_premise.serialize()
        examples.append(
            {
                "problem": state_name,
                "state_name": state_name,
                "prem_name": pos_name,
                "label": 1,
                "proof_used": 1,
                "pair_weight": float(positive_weight),
                "group_id": group_id,
                "file_path": theorem["file_path"],
                "theorem_full_name": theorem["full_name"],
                "tactic_idx": tactic_idx,
                "candidate_source": "positive",
                "premise_full_name": pos_premise.full_name,
            }
        )

    premises_in_file = []
    premises_outside_file = []
    accessible = corpus.get_accessible_premises(context.file_path, context.theorem_pos)
    for p in accessible:
        if p in pos_premises:
            continue
        if p.path == context.file_path:
            premises_in_file.append(p)
        else:
            premises_outside_file.append(p)

    n_in = min(len(premises_in_file), num_in_file_negatives)
    n_total = min(len(premises_in_file) + len(premises_outside_file), num_negatives)
    n_out = max(0, n_total - n_in)
    chosen = rng.sample(premises_in_file, n_in) if n_in else []
    if n_out:
        if len(premises_outside_file) <= n_out:
            chosen += premises_outside_file
        else:
            chosen += rng.sample(premises_outside_file, n_out)

    for neg_premise in chosen:
        neg_name = safe_name(f"prem__{neg_premise.path}__{neg_premise.full_name}")
        texts[neg_name] = neg_premise.serialize()
        examples.append(
            {
                "problem": state_name,
                "state_name": state_name,
                "prem_name": neg_name,
                "label": 0,
                "proof_used": 0,
                "pair_weight": 1.0,
                "group_id": group_id,
                "file_path": theorem["file_path"],
                "theorem_full_name": theorem["full_name"],
                "tactic_idx": tactic_idx,
                "candidate_source": "negative",
                "premise_full_name": neg_premise.full_name,
            }
        )
    return examples


def build_eval_examples(
    theorem, tactic_idx, context, pos_premises, corpus, *,
    texts, group_id, eval_pool_size
):
    state_name = safe_name(f"state__{theorem['file_path']}__{theorem['full_name']}__{tactic_idx}")
    state_text = context.serialize()
    texts[state_name] = state_text
    pos_keys = {(p.path, p.full_name) for p in pos_premises}
    accessible = corpus.get_accessible_premises(context.file_path, context.theorem_pos)

    candidate_rows = []
    for p in pos_premises:
        name = safe_name(f"prem__{p.path}__{p.full_name}")
        texts[name] = p.serialize()
        candidate_rows.append((1.0, p, 1, "positive"))

    scored_negatives = []
    for p in accessible:
        key = (p.path, p.full_name)
        if key in pos_keys:
            continue
        score = lexical_score(state_text, p.serialize())
        scored_negatives.append((score, p))
    scored_negatives.sort(key=lambda x: x[0], reverse=True)
    neg_budget = max(0, eval_pool_size - len(candidate_rows))
    for score, p in scored_negatives[:neg_budget]:
        name = safe_name(f"prem__{p.path}__{p.full_name}")
        texts[name] = p.serialize()
        candidate_rows.append((score, p, 0, "lexical_shortlist"))

    examples = []
    for _, premise, label, source in candidate_rows:
        prem_name = safe_name(f"prem__{premise.path}__{premise.full_name}")
        examples.append(
            {
                "problem": state_name,
                "state_name": state_name,
                "prem_name": prem_name,
                "label": int(label),
                "proof_used": int(label),
                "pair_weight": 1.0,
                "group_id": group_id,
                "file_path": theorem["file_path"],
                "theorem_full_name": theorem["full_name"],
                "tactic_idx": tactic_idx,
                "candidate_source": source,
                "premise_full_name": premise.full_name,
            }
        )
    return examples


def process_split(path, corpus, split_name, *, texts, group_id_start, max_theorems, max_states_per_theorem,
                  num_negatives, num_in_file_negatives, positive_weight, eval_pool_size, rng):
    data = load_split(path)
    if max_theorems:
        data = data[:max_theorems]
    examples = []
    group_id = group_id_start
    kept_states = 0
    skipped_states = 0
    for theorem in data:
        states_seen = 0
        for i, tac in enumerate(theorem["traced_tactics"]):
            if max_states_per_theorem and states_seen >= max_states_per_theorem:
                break
            context = Context(
                theorem["file_path"],
                theorem["full_name"],
                Pos(*theorem["start"]),
                tac["state_before"],
            )
            pos_premises = get_all_pos_premises(tac["annotated_tactic"], corpus)
            if not pos_premises:
                skipped_states += 1
                continue
            if split_name == "train":
                rows = build_train_examples(
                    theorem, i, context, pos_premises, corpus,
                    texts=texts,
                    group_id=group_id,
                    num_negatives=num_negatives,
                    num_in_file_negatives=num_in_file_negatives,
                    positive_weight=positive_weight,
                    rng=rng,
                )
            else:
                rows = build_eval_examples(
                    theorem, i, context, pos_premises, corpus,
                    texts=texts,
                    group_id=group_id,
                    eval_pool_size=eval_pool_size,
                )
            if rows:
                examples.extend(rows)
                group_id += 1
                states_seen += 1
                kept_states += 1
    return examples, group_id, {"kept_states": kept_states, "skipped_states": skipped_states}


def main():
    parser = argparse.ArgumentParser(description="Prepare LeanDojo benchmark for local-proof-witness premise retrieval.")
    parser.add_argument("--benchmark_dir", required=True, help="Directory containing corpus.jsonl and a split folder such as random/ or novel_premises/.")
    parser.add_argument("--split_name", choices=["random", "novel_premises"], default="random")
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--max_theorems", type=int, default=0)
    parser.add_argument("--max_states_per_theorem", type=int, default=0)
    parser.add_argument("--num_negatives", type=int, default=8)
    parser.add_argument("--num_in_file_negatives", type=int, default=2)
    parser.add_argument("--eval_pool_size", type=int, default=256)
    parser.add_argument("--positive_weight", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    benchmark_dir = args.benchmark_dir
    corpus_path = osp.join(benchmark_dir, "corpus.jsonl")
    split_dir = osp.join(benchmark_dir, args.split_name)
    if not osp.isfile(corpus_path):
        raise ValueError(f"corpus.jsonl not found under {benchmark_dir}")
    if not osp.isdir(split_dir):
        raise ValueError(f"split directory not found: {split_dir}")

    os.makedirs(args.output_root, exist_ok=True)
    metadata_dir = osp.join(args.output_root, "metadata")
    os.makedirs(metadata_dir, exist_ok=True)
    rng = random.Random(args.seed)

    corpus = Corpus(corpus_path)
    texts = {}
    node_dict = {"<UNK>": 0}
    graph_cache = {}

    all_examples = {}
    split_stats = {}
    group_id = 0

    for split_file, output_split in [("train.json", "train"), ("val.json", "valid"), ("test.json", "test")]:
        examples, group_id, stats = process_split(
            osp.join(split_dir, split_file),
            corpus,
            output_split,
            texts=texts,
            group_id_start=group_id,
            max_theorems=args.max_theorems,
            max_states_per_theorem=args.max_states_per_theorem,
            num_negatives=args.num_negatives,
            num_in_file_negatives=args.num_in_file_negatives,
            positive_weight=args.positive_weight,
            eval_pool_size=args.eval_pool_size,
            rng=rng,
        )
        all_examples[output_split] = examples
        split_stats[output_split] = {
            **stats,
            "num_examples": len(examples),
            "num_groups": len({ex["group_id"] for ex in examples}),
        }

    all_examples["valid_all"] = list(all_examples["valid"])
    all_examples["test_all"] = list(all_examples["test"])

    for split, rows in all_examples.items():
        raw_dir = osp.join(args.output_root, split, "raw")
        os.makedirs(raw_dir, exist_ok=True)
        write_json(rows, osp.join(raw_dir, f"{split}.json"))

    for key, text in texts.items():
        kind = "state" if key.startswith("state__") else "premise"
        cache_key = (kind, text)
        if cache_key not in graph_cache:
            graph_cache[cache_key] = sorted({node.name for node in Graph(text, kind=kind).graph})
        for name in graph_cache[cache_key]:
            if name not in node_dict:
                node_dict[name] = len(node_dict)

    write_json(texts, osp.join(args.output_root, "texts.json"))
    save_pickle(node_dict, osp.join(args.output_root, "node_dict.pkl"))
    write_json(
        {
            "benchmark_dir": osp.abspath(benchmark_dir),
            "split_name": args.split_name,
            "max_theorems": args.max_theorems,
            "max_states_per_theorem": args.max_states_per_theorem,
            "num_negatives": args.num_negatives,
            "num_in_file_negatives": args.num_in_file_negatives,
            "eval_pool_size": args.eval_pool_size,
            "positive_weight": args.positive_weight,
            "vocab_size": len(node_dict),
            "num_texts": len(texts),
            "split_stats": split_stats,
        },
        osp.join(metadata_dir, "prepare_summary.json"),
    )
    print(f"[prepare] texts={len(texts)} vocab={len(node_dict)}")
    print(f"[prepare] split_stats={split_stats}")
    print(f"[prepare] output_root={args.output_root}")


if __name__ == "__main__":
    main()
