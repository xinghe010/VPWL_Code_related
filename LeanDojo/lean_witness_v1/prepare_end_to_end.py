import argparse
import heapq
import json
import math
import os
import os.path as osp
import re
import time
from collections import Counter, OrderedDict, defaultdict

from .io import Corpus, MARK_END_SYMBOL, MARK_START_SYMBOL, Pos, read_json, safe_name, write_json


TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_'.]*|\u2115|\u2124|\u211a|\u211d")


def tokens(text):
    text = text.replace(MARK_START_SYMBOL, " ").replace(MARK_END_SYMBOL, " ")
    return TOKEN_RE.findall(text)


def namespace_root(token):
    return token.split(".", 1)[0] if "." in token else None


def goal_tokens(text):
    goal = text.rsplit("\u22a2", 1)[-1]
    return set(tokens(goal))


def premise_key(premise):
    return (
        premise.path,
        premise.full_name,
        premise.start.line,
        premise.start.column,
    )


def premise_name(premise):
    return safe_name(f"prem__{premise.path}__{premise.full_name}")


class LexicalIndex:
    def __init__(self, corpus, query_vocab, max_df_ratio=0.5):
        self.docs = []
        self.key_to_id = {}
        self.name_to_id = {}
        for premise in corpus.all_premises:
            key = premise_key(premise)
            if key in self.key_to_id:
                continue
            self.key_to_id[key] = len(self.docs)
            self.name_to_id[premise_name(premise)] = len(self.docs)
            self.docs.append(premise)

        self.doc_len = [0] * len(self.docs)
        self.doc_unique_len = [0] * len(self.docs)
        self.doc_freq = Counter()
        self.postings = defaultdict(list)
        self.namespace_freq = Counter()
        self.namespace_postings = defaultdict(list)
        total_len = 0
        query_vocab = set(query_vocab)
        query_namespaces = {
            root for token in query_vocab if (root := namespace_root(token)) is not None
        }

        for doc_id, premise in enumerate(self.docs):
            counts = Counter(tokens(premise.serialize()))
            length = sum(counts.values())
            self.doc_len[doc_id] = length
            self.doc_unique_len[doc_id] = len(counts)
            total_len += length
            for token, tf in counts.items():
                if token not in query_vocab:
                    continue
                self.doc_freq[token] += 1
                self.postings[token].append((doc_id, tf))
            roots = {
                root for token in counts if (root := namespace_root(token)) is not None
            }
            for root in roots & query_namespaces:
                self.namespace_freq[root] += 1
                self.namespace_postings[root].append(doc_id)

        self.num_docs = len(self.docs)
        self.avg_len = total_len / max(1, self.num_docs)
        self.max_df_ratio = max_df_ratio

    def doc_id(self, premise):
        return self.key_to_id.get(premise_key(premise))

    def _active_query(self, query_text):
        query_counts = Counter(tokens(query_text))
        return {
            token: count
            for token, count in query_counts.items()
            if self.doc_freq.get(token, 0) > 0
            and self.doc_freq[token] / max(1, self.num_docs) <= self.max_df_ratio
        }

    def _bm25_scores(self, query_counts, accessible_set):
        scores = defaultdict(float)
        for token, query_tf in query_counts.items():
            df = self.doc_freq[token]
            idf = math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))
            for doc_id, tf in self.postings[token]:
                if doc_id not in accessible_set:
                    continue
                doc_len = self.doc_len[doc_id]
                denom = tf + 1.5 * (1.0 - 0.75 + 0.75 * doc_len / max(1e-12, self.avg_len))
                scores[doc_id] += query_tf * idf * tf * 2.5 / max(1e-12, denom)
        return scores

    def _symbol_scores(self, query_text, query_counts, accessible_set):
        scores = defaultdict(float)
        goal = goal_tokens(query_text)
        for token in query_counts:
            df = self.doc_freq[token]
            idf = math.log(1.0 + self.num_docs / max(1, df))
            weight = idf * (2.0 if token in goal else 1.0)
            for doc_id, _ in self.postings[token]:
                if doc_id in accessible_set:
                    scores[doc_id] += weight
        query_roots = {
            root for token in query_counts if (root := namespace_root(token)) is not None
        }
        for root in query_roots:
            df = self.namespace_freq.get(root, 0)
            if df == 0:
                continue
            weight = 0.35 * math.log(1.0 + self.num_docs / df)
            for doc_id in self.namespace_postings[root]:
                if doc_id in accessible_set:
                    scores[doc_id] += weight
        return scores

    @staticmethod
    def _top(scores, limit):
        return heapq.nlargest(
            min(limit, len(scores)),
            scores.items(),
            key=lambda item: (item[1], -item[0]),
        )

    def _hybrid_scores(self, query_text, query_counts, accessible_ids, accessible_set,
                       query_file, limit):
        pool_limit = max(limit * 4, 512)
        rankings = []
        rankings.append(self._top(self._bm25_scores(query_counts, accessible_set), pool_limit))
        rankings.append(self._top(self._symbol_scores(query_text, query_counts, accessible_set), pool_limit))
        if query_file:
            local_ids = [
                doc_id for doc_id in accessible_ids if self.docs[doc_id].path == query_file
            ]
            local_ids.sort(
                key=lambda doc_id: (
                    self.docs[doc_id].end.line,
                    self.docs[doc_id].end.column,
                    -doc_id,
                ),
                reverse=True,
            )
            rankings.append([(doc_id, 1.0) for doc_id in local_ids[:pool_limit]])

        fused = defaultdict(float)
        for ranking in rankings:
            for rank, (doc_id, _) in enumerate(ranking, start=1):
                fused[doc_id] += 1.0 / (60.0 + rank)
        return fused

    def retrieve(self, query_text, accessible_ids, method, limit, query_file=None):
        accessible_ids = list(dict.fromkeys(accessible_ids))
        accessible_set = set(accessible_ids)
        query_counts = self._active_query(query_text)

        if method == "bm25":
            scores = self._bm25_scores(query_counts, accessible_set)
        elif method == "jaccard":
            scores = defaultdict(float)
            intersection = Counter()
            for token in query_counts:
                for doc_id, _ in self.postings[token]:
                    if doc_id in accessible_set:
                        intersection[doc_id] += 1
            query_size = len(query_counts)
            for doc_id, shared in intersection.items():
                union = query_size + self.doc_unique_len[doc_id] - shared
                scores[doc_id] = shared / max(1, union)
        elif method == "hybrid":
            scores = self._hybrid_scores(
                query_text,
                query_counts,
                accessible_ids,
                accessible_set,
                query_file,
                limit,
            )
        else:
            raise ValueError(f"unknown retrieval method: {method}")

        top = self._top(scores, limit)
        selected = {doc_id for doc_id, _ in top}
        if len(top) < min(limit, len(accessible_ids)):
            for doc_id in sorted(accessible_ids):
                if doc_id in selected:
                    continue
                top.append((doc_id, 0.0))
                selected.add(doc_id)
                if len(top) >= limit:
                    break
        return top[:limit]


def load_theorem_positions(benchmark_dir, split_name, prepared_split):
    source_name = {"train": "train.json", "valid": "val.json", "test": "test.json"}[prepared_split]
    rows = read_json(osp.join(benchmark_dir, split_name, source_name))
    return {
        (row["file_path"], row["full_name"]): Pos(*row["start"])
        for row in rows
    }


def group_examples(examples):
    grouped = defaultdict(list)
    for example in examples:
        grouped[example["problem"]].append(example)
    return grouped


def ranking_item(row):
    return {
        "premise": row["prem_name"],
        "score": float(row["retrieval_score"]),
        "retrieval_score": float(row["retrieval_score"]),
        "candidate_rank": int(row["candidate_rank"]),
        "label": int(row["label"]),
        "state_name": row["state_name"],
        "theorem_full_name": row["theorem_full_name"],
        "premise_full_name": row["premise_full_name"],
        "candidate_source": row["candidate_source"],
        "candidate_retriever": row["candidate_retriever"],
        "num_total_positives": int(row["num_total_positives"]),
    }


def atomic_write_json(payload, path, indent=2):
    os.makedirs(osp.dirname(path), exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=indent, ensure_ascii=False)
    os.replace(tmp_path, path)


def output_split_name(split, method):
    if split == "train":
        return f"train_hard_{method}"
    return f"{split}_e2e_{method}"


def make_candidate_row(first, problem, premise, prem_name, *, label, source,
                       method, rank, score, total_positives):
    return {
        "problem": problem,
        "state_name": first["state_name"],
        "prem_name": prem_name,
        "label": int(label),
        "proof_used": int(label),
        "pair_weight": float(first.get("pair_weight", 1.0)) if label else 1.0,
        "group_id": int(first["group_id"]),
        "file_path": first["file_path"],
        "theorem_full_name": first["theorem_full_name"],
        "tactic_idx": int(first["tactic_idx"]),
        "candidate_source": source,
        "candidate_retriever": method,
        "candidate_rank": int(rank),
        "retrieval_score": float(score),
        "premise_full_name": premise.full_name,
        "premise_path": premise.path,
        "num_total_positives": int(total_positives),
    }


def build_group_rows(index, source_rows, retrieved, method, *, split,
                     train_negative_limit):
    first = source_rows[0]
    problem = first["problem"]
    positive_source = {
        row["prem_name"]: row
        for row in source_rows
        if int(row.get("label", 0)) == 1
    }
    positive_names = set(positive_source)
    total_positives = len(positive_names)
    retrieved_by_name = {}
    for rank, (doc_id, score) in enumerate(retrieved, start=1):
        retrieved_by_name[premise_name(index.docs[doc_id])] = (rank, score, doc_id)

    if split != "train":
        rows = []
        for rank, (doc_id, score) in enumerate(retrieved, start=1):
            premise = index.docs[doc_id]
            prem_name = premise_name(premise)
            rows.append(
                make_candidate_row(
                    first,
                    problem,
                    premise,
                    prem_name,
                    label=prem_name in positive_names,
                    source=f"{method}_accessible",
                    method=method,
                    rank=rank,
                    score=score,
                    total_positives=total_positives,
                )
            )
        return rows

    # Training supervision may inject known positives; validation and test never do.
    rows = []
    for fallback_rank, prem_name in enumerate(sorted(positive_names), start=len(retrieved) + 1):
        doc_id = index.name_to_id.get(prem_name)
        if doc_id is None:
            raise ValueError(f"positive premise is missing from corpus index: {prem_name}")
        rank, score, _ = retrieved_by_name.get(prem_name, (fallback_rank, 0.0, doc_id))
        rows.append(
            make_candidate_row(
                positive_source[prem_name],
                problem,
                index.docs[doc_id],
                prem_name,
                label=1,
                source="positive_injected_train",
                method=method,
                rank=rank,
                score=score,
                total_positives=total_positives,
            )
        )

    negatives = 0
    for rank, (doc_id, score) in enumerate(retrieved, start=1):
        premise = index.docs[doc_id]
        prem_name = premise_name(premise)
        if prem_name in positive_names:
            continue
        rows.append(
            make_candidate_row(
                first,
                problem,
                premise,
                prem_name,
                label=0,
                source=f"{method}_hard_negative",
                method=method,
                rank=rank,
                score=score,
                total_positives=total_positives,
            )
        )
        negatives += 1
        if negatives >= train_negative_limit:
            break
    if not positive_names or negatives == 0:
        raise ValueError(
            f"train group {problem} is not rank-trainable: "
            f"positives={len(positive_names)} negatives={negatives}"
        )
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Build non-oracle lexical Top-K candidates from all accessible Lean premises."
    )
    parser.add_argument("--benchmark_dir", required=True)
    parser.add_argument("--split_name", choices=["random", "novel_premises"], required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["jaccard", "bm25", "hybrid"],
        default=["hybrid"],
    )
    parser.add_argument("--candidate_limit", type=int, default=256)
    parser.add_argument("--train_negative_limit", type=int, default=15)
    parser.add_argument("--max_df_ratio", type=float, default=0.5)
    parser.add_argument("--access_cache_size", type=int, default=32)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["train", "valid", "test"],
        default=["train", "valid", "test"],
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--write_rankings", action="store_true",
                        help="Also materialize lexical ranking JSON; raw candidate files are always written.")
    args = parser.parse_args()

    summary_path = osp.join(args.data_root, "metadata", "premise_retrieval_summary.json")
    required = [
        osp.join(
            args.data_root,
            output_split_name(split, method),
            "raw",
            f"{output_split_name(split, method)}.json",
        )
        for split in args.splits
        for method in args.methods
    ]
    if not args.force and osp.isfile(summary_path) and all(osp.isfile(path) for path in required):
        previous = read_json(summary_path)
        reusable = (
            int(previous.get("protocol_version", 0)) == 2
            and int(previous.get("candidate_limit", 0)) == args.candidate_limit
            and int(previous.get("train_negative_limit", 0)) == args.train_negative_limit
            and float(previous.get("max_df_ratio", -1.0)) == args.max_df_ratio
            and set(previous.get("requested_methods", [])) == set(args.methods)
            and set(previous.get("requested_splits", [])) == set(args.splits)
        )
        if reusable:
            print(f"[e2e-prepare] reuse {summary_path}")
            return

    started = time.time()
    corpus = Corpus(osp.join(args.benchmark_dir, "corpus.jsonl"))
    texts_path = osp.join(args.data_root, "texts.json")
    texts = read_json(texts_path)
    split_payloads = {}
    query_vocab = set()

    for split in args.splits:
        raw_path = osp.join(args.data_root, split, "raw", f"{split}.json")
        examples = read_json(raw_path)
        grouped = group_examples(examples)
        split_payloads[split] = grouped
        for rows in grouped.values():
            query_vocab.update(tokens(texts[rows[0]["state_name"]]))

    print(
        f"[e2e-index] premises={len(corpus.all_premises)} query_vocab={len(query_vocab)}",
        flush=True,
    )
    index = LexicalIndex(corpus, query_vocab, max_df_ratio=args.max_df_ratio)
    summary = {
        "benchmark_dir": osp.abspath(args.benchmark_dir),
        "split_name": args.split_name,
        "protocol_version": 2,
        "candidate_limit": args.candidate_limit,
        "train_negative_limit": args.train_negative_limit,
        "max_df_ratio": args.max_df_ratio,
        "requested_methods": list(args.methods),
        "requested_splits": list(args.splits),
        "methods": {},
    }
    accessible_cache = OrderedDict()

    for split in args.splits:
        theorem_positions = load_theorem_positions(args.benchmark_dir, args.split_name, split)
        grouped = split_payloads[split]
        for method in args.methods:
            output_split = output_split_name(split, method)
            output_rows = []
            rankings = {} if args.write_rankings else None
            recall_sum = 0.0
            zero_retrieved_groups = 0
            accessible_total = 0

            for group_index, (problem, source_rows) in enumerate(grouped.items(), start=1):
                first = source_rows[0]
                theorem_key = (first["file_path"], first["theorem_full_name"])
                theorem_pos = theorem_positions.get(theorem_key)
                if theorem_pos is None:
                    raise ValueError(f"theorem position not found for {theorem_key}")
                if theorem_key not in accessible_cache:
                    ids = []
                    for premise in corpus.get_accessible_premises(first["file_path"], theorem_pos):
                        doc_id = index.doc_id(premise)
                        if doc_id is not None:
                            ids.append(doc_id)
                    accessible_cache[theorem_key] = list(dict.fromkeys(ids))
                    accessible_cache.move_to_end(theorem_key)
                    while len(accessible_cache) > args.access_cache_size:
                        accessible_cache.popitem(last=False)
                    while len(corpus.import_cache) > args.access_cache_size:
                        corpus.import_cache.pop(next(iter(corpus.import_cache)))
                else:
                    accessible_cache.move_to_end(theorem_key)
                accessible_ids = accessible_cache[theorem_key]
                accessible_total += len(accessible_ids)

                positive_names = {
                    row["prem_name"] for row in source_rows if int(row.get("label", 0)) == 1
                }
                total_positives = len(positive_names)
                retrieved = index.retrieve(
                    texts[first["state_name"]],
                    accessible_ids,
                    method,
                    args.candidate_limit,
                    query_file=first["file_path"],
                )
                retrieved_names = {
                    premise_name(index.docs[doc_id]) for doc_id, _ in retrieved
                }
                retrieved_positives = len(positive_names & retrieved_names)
                group_rows = build_group_rows(
                    index,
                    source_rows,
                    retrieved,
                    method,
                    split=split,
                    train_negative_limit=args.train_negative_limit,
                )
                for row in group_rows:
                    doc_id = index.name_to_id[row["prem_name"]]
                    texts[row["prem_name"]] = index.docs[doc_id].serialize()
                output_rows.extend(group_rows)
                recall_sum += retrieved_positives / max(1, total_positives)
                if retrieved_positives == 0:
                    zero_retrieved_groups += 1
                if rankings is not None:
                    rankings[problem] = [ranking_item(row) for row in group_rows]

                if group_index % 100 == 0 or group_index == len(grouped):
                    print(
                        f"[e2e {split} {method}] {group_index}/{len(grouped)}",
                        flush=True,
                    )

            raw_path = osp.join(args.data_root, output_split, "raw", f"{output_split}.json")
            atomic_write_json(output_rows, raw_path, indent=None)
            ranking_path = None
            if rankings is not None:
                ranking_path = osp.join(
                    args.data_root,
                    "metadata",
                    "e2e_rankings",
                    f"{output_split}_rankings.json",
                )
                atomic_write_json(
                    {
                        "method": method,
                        "split": output_split,
                        "candidate_retriever": method,
                        "rankings": rankings,
                    },
                    ranking_path,
                    indent=None,
                )
            key = f"{split}:{method}"
            summary["methods"][key] = {
                "groups": len(grouped),
                "examples": len(output_rows),
                f"candidate_recall@{args.candidate_limit}": recall_sum / max(1, len(grouped)),
                "zero_retrieved_positive_groups": zero_retrieved_groups,
                "mean_accessible_premises": accessible_total / max(1, len(grouped)),
                "raw_path": raw_path,
                "ranking_path": ranking_path,
            }

    atomic_write_json(texts, texts_path)
    summary["seconds"] = time.time() - started
    write_json(summary, summary_path)
    print(f"[e2e-prepare] wrote {summary_path} seconds={summary['seconds']:.1f}")


if __name__ == "__main__":
    main()
