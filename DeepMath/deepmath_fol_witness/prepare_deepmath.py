import argparse
import os
import os.path as osp
import random
import re
import time
from collections import Counter, OrderedDict

from .formula_parser import fof_formula_transformer
from .graph import Graph
from .io import safe_name, save_pickle, split_problem_records, write_json, write_jsonl


def formula_node_names(formula, rename=False):
    tree = fof_formula_transformer(formula)
    graph = Graph(tree, rename).graph
    return sorted({node.name for node in graph})


def parse_and_add_vocab(node_dict, formula, rename=False, cache=None):
    cache = cache if cache is not None else {}
    if formula in cache:
        node_names = cache[formula]
        if node_names is False:
            return False
    else:
        try:
            node_names = formula_node_names(formula, rename=rename)
        except Exception:
            cache[formula] = False
            return False
        cache[formula] = node_names
    for name in node_names:
        if name not in node_dict:
            node_dict[name] = len(node_dict)
    return True


def parse_deepmath_file(path):
    conjecture = None
    positives = []
    negatives = []
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            tag = line[0]
            body = line[1:].strip()
            if tag == "C":
                conjecture = body
            elif tag == "+":
                positives.append(body)
            elif tag == "-":
                negatives.append(body)
    return conjecture, positives, negatives


def strip_inline_comment(text):
    if "%" in text:
        text = text.split("%", 1)[0]
    return text.strip()


def minify_formula(text):
    return re.sub(r"\s+", " ", text.strip())


def split_annotated(stmt):
    text = minify_formula(stmt)
    if not text.endswith("."):
        text += "."
    lower = text.lower()
    if lower.startswith("fof("):
        kind = "fof"
    elif lower.startswith("cnf("):
        kind = "cnf"
    else:
        raise ValueError(f"not a supported annotated statement: {text[:80]}")
    inner = text[text.find("(") + 1 : -2].strip()
    first = inner.find(",")
    if first < 0:
        raise ValueError(f"missing first comma: {text[:80]}")
    second = inner.find(",", first + 1)
    if second < 0:
        raise ValueError(f"missing second comma: {text[:80]}")
    name = inner[:first].strip()
    role = inner[first + 1 : second].strip()
    body = inner[second + 1 :].strip()
    return kind, name, role, body


VARIABLE_RE = re.compile(r"\b[A-Z][A-Za-z0-9_]*\b")


def cnf_to_fof(stmt, new_name, new_role=None):
    _, _, role, body = split_annotated(stmt)
    role = new_role or role
    variables = sorted(set(VARIABLE_RE.findall(body)))
    body = body.strip()
    if variables:
        var_list = ",".join(variables)
        formula = f"(! [{var_list}] : ({body}))"
    else:
        formula = f"({body})"
    return f"fof({new_name},{role},{formula})."


def make_statement(name, role, body):
    body = minify_formula(strip_inline_comment(body))
    if body.endswith("."):
        body = body[:-1].strip()
    return f"fof({name},{role},{body})."


def normalize_formula_payload(text, new_name, new_role):
    text = minify_formula(strip_inline_comment(text))
    if not text:
        return None
    lower = text.lower()
    if lower.startswith("fof("):
        _, _, _, body = split_annotated(text)
        return f"fof({new_name},{new_role},{body})."
    if lower.startswith("cnf("):
        return cnf_to_fof(text, new_name=new_name, new_role=new_role)
    return make_statement(new_name, new_role, text)


def source_statement_name(text, fallback):
    cleaned = minify_formula(strip_inline_comment(text))
    if cleaned.lower().startswith(("fof(", "cnf(")):
        try:
            _, name, _, _ = split_annotated(cleaned)
            # Unquoted TPTP identifiers are already valid names. Preserve
            # repeated underscores because Mizar40 chronology uses them in
            # generated requirement formulas such as rqSucc__... .
            if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
                return name
            return safe_name(name)
        except ValueError:
            pass
    return safe_name(fallback)


def build_examples_for_record(record, split_name, neg_per_pos, positive_weight, seed):
    rng = random.Random(seed)
    positives = list(record["positive_premises"])
    negatives = list(record["negative_premises"])
    if split_name == "train" and neg_per_pos > 0:
        rng.shuffle(negatives)
        n_neg = min(len(negatives), max(1, len(positives) * neg_per_pos))
        chosen_negatives = negatives[:n_neg]
    else:
        chosen_negatives = negatives
    selected = [(name, 1) for name in positives] + [(name, 0) for name in chosen_negatives]
    rng.shuffle(selected)
    examples = []
    for premise, label in selected:
        examples.append(
            {
                "problem": record["problem"],
                "domain": record["domain"],
                "conj_name": record["conjecture"],
                "prem_name": premise,
                "label": int(label),
                "proof_used": int(label),
                "pair_weight": float(positive_weight if split_name == "train" and label else 1.0),
            }
        )
    return examples


def write_split(output_root, split_name, examples):
    raw_dir = osp.join(output_root, split_name, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    write_json(examples, osp.join(raw_dir, f"{split_name}.json"))


def main():
    parser = argparse.ArgumentParser(description="Prepare JUrban DeepMath nndata for local-proof-witness premise selection.")
    parser.add_argument("--dataset_dir", required=True, help="Path to JUrban/deepmath repository or its nndata subdirectory.")
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--valid_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--neg_per_pos",
        type=int,
        default=0,
        help=(
            "Training negatives per positive. Use 0 (the default) to retain "
            "the official approximately balanced hard-negative pairs."
        ),
    )
    parser.add_argument(
        "--positive_weight",
        type=float,
        default=1.0,
        help="Positive-example training weight; 1.0 is the binary benchmark protocol.",
    )
    parser.add_argument("--max_files", type=int, default=0)
    parser.add_argument("--progress_every", type=int, default=20)
    parser.add_argument("--rename", action="store_true")
    args = parser.parse_args()

    if args.valid_ratio <= 0 or args.test_ratio <= 0:
        raise ValueError("valid_ratio and test_ratio must both be positive")
    if args.valid_ratio + args.test_ratio >= 1:
        raise ValueError("valid_ratio + test_ratio must be less than 1")
    if args.positive_weight <= 0:
        raise ValueError("positive_weight must be positive")

    nndata_dir = args.dataset_dir
    if osp.isdir(osp.join(args.dataset_dir, "nndata")):
        nndata_dir = osp.join(args.dataset_dir, "nndata")
    if not osp.isdir(nndata_dir):
        raise ValueError(f"nndata directory not found under {args.dataset_dir}")

    os.makedirs(args.output_root, exist_ok=True)
    metadata_dir = osp.join(args.output_root, "metadata")
    os.makedirs(metadata_dir, exist_ok=True)

    files = sorted(
        osp.join(nndata_dir, name)
        for name in os.listdir(nndata_dir)
        if osp.isfile(osp.join(nndata_dir, name))
    )
    if args.max_files:
        files = files[: args.max_files]

    statements = OrderedDict()
    records = []
    rejects = []
    reject_reason_counts = Counter()
    node_dict = {"<UNK>": 0}
    formula_cache = {}
    total_files = len(files)
    total_positive_lines = 0
    total_negative_lines = 0
    kept_positive = 0
    kept_negative = 0
    t0 = time.time()

    print(
        f"[prepare-start] files={total_files} progress_every={args.progress_every} nndata_dir={nndata_dir}",
        flush=True,
    )

    for idx, path in enumerate(files, start=1):
        stem = osp.splitext(osp.basename(path))[0]
        conjecture_text, pos_texts, neg_texts = parse_deepmath_file(path)
        total_positive_lines += len(pos_texts)
        total_negative_lines += len(neg_texts)

        if conjecture_text is None or not pos_texts or not neg_texts:
            reason = "missing_conjecture_or_pos_or_neg"
            rejects.append({"problem": stem, "reason": reason})
            reject_reason_counts[reason] += 1
            if args.progress_every > 0 and (idx % args.progress_every == 0 or idx == total_files):
                print(
                    f"[prepare-progress] files={idx}/{total_files} kept={len(records)} "
                    f"rejected={len(rejects)} vocab={len(node_dict)} elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )
            continue

        problem = (
            stem
            if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", stem)
            else safe_name(stem)
        )
        conj_name = source_statement_name(conjecture_text, stem)
        conjecture_formula = normalize_formula_payload(
            conjecture_text, conj_name, "axiom"
        )
        if conjecture_formula is None:
            reason = "empty_conjecture_after_clean"
            rejects.append({"problem": stem, "reason": reason})
            reject_reason_counts[reason] += 1
            continue
        if not parse_and_add_vocab(node_dict, conjecture_formula, rename=args.rename, cache=formula_cache):
            reason = "conjecture_parser_reject"
            rejects.append({"problem": stem, "reason": reason})
            reject_reason_counts[reason] += 1
            continue
        existing = statements.get(conj_name)
        if existing is not None and existing != conjecture_formula:
            reason = "conjecture_name_collision"
            rejects.append({"problem": stem, "reason": reason})
            reject_reason_counts[reason] += 1
            continue
        statements[conj_name] = conjecture_formula

        positive_premises = []
        negative_premises = []
        local_rejects = 0

        for p_idx, body in enumerate(pos_texts, start=1):
            prem_name = source_statement_name(
                body, f"{problem}__pos{p_idx:04d}"
            )
            formula = normalize_formula_payload(body, prem_name, "axiom")
            if formula is None:
                local_rejects += 1
                continue
            if not parse_and_add_vocab(node_dict, formula, rename=args.rename, cache=formula_cache):
                local_rejects += 1
                continue
            existing = statements.get(prem_name)
            if existing is not None and existing != formula:
                local_rejects += 1
                continue
            statements[prem_name] = formula
            if prem_name not in positive_premises:
                positive_premises.append(prem_name)
            kept_positive += 1

        for n_idx, body in enumerate(neg_texts, start=1):
            prem_name = source_statement_name(
                body, f"{problem}__neg{n_idx:04d}"
            )
            formula = normalize_formula_payload(body, prem_name, "axiom")
            if formula is None:
                local_rejects += 1
                continue
            if not parse_and_add_vocab(node_dict, formula, rename=args.rename, cache=formula_cache):
                local_rejects += 1
                continue
            existing = statements.get(prem_name)
            if existing is not None and existing != formula:
                local_rejects += 1
                continue
            statements[prem_name] = formula
            if (
                prem_name not in negative_premises
                and prem_name not in positive_premises
            ):
                negative_premises.append(prem_name)
            kept_negative += 1

        if not positive_premises or not negative_premises:
            reason = "no_parseable_positive_or_negative"
            rejects.append(
                {
                    "problem": stem,
                    "reason": reason,
                    "rejected_local_formulas": local_rejects,
                }
            )
            reject_reason_counts[reason] += 1
            continue

        records.append(
            {
                "problem": problem,
                "source_problem": stem,
                "domain": "DEEPMATH",
                "path": osp.abspath(path),
                "conjecture": conj_name,
                "theorem_name": stem,
                "premises": positive_premises + negative_premises,
                "positive_premises": positive_premises,
                "negative_premises": negative_premises,
                "num_premises": len(positive_premises) + len(negative_premises),
                "num_positive": len(positive_premises),
                "num_negative": len(negative_premises),
            }
        )

        if args.progress_every > 0 and (idx % args.progress_every == 0 or idx == total_files):
            print(
                f"[prepare-progress] files={idx}/{total_files} kept={len(records)} "
                f"rejected={len(rejects)} vocab={len(node_dict)} "
                f"kept_pos={kept_positive}/{total_positive_lines} "
                f"kept_neg={kept_negative}/{total_negative_lines} "
                f"elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    train_records, valid_records, test_records = split_problem_records(
        records,
        valid_ratio=args.valid_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    split_records = {"train": train_records, "valid": valid_records, "test": test_records}
    write_json(
        {
            "seed": args.seed,
            "valid_ratio": args.valid_ratio,
            "test_ratio": args.test_ratio,
            "train": [record["problem"] for record in train_records],
            "valid": [record["problem"] for record in valid_records],
            "test": [record["problem"] for record in test_records],
        },
        osp.join(metadata_dir, "split_manifest.json"),
    )
    split_examples = {}
    for split, rows in split_records.items():
        examples = []
        for offset, record in enumerate(rows):
            examples.extend(
                build_examples_for_record(
                    record,
                    split,
                    neg_per_pos=args.neg_per_pos,
                    positive_weight=args.positive_weight,
                    seed=args.seed + offset,
                )
            )
        split_examples[split] = examples
        write_split(args.output_root, split, examples)

    write_split(args.output_root, "valid_all", list(split_examples["valid"]))
    write_split(args.output_root, "test_all", list(split_examples["test"]))

    statements_path = osp.join(args.output_root, "statements")
    with open(statements_path, "w", encoding="utf-8") as handle:
        for formula in statements.values():
            handle.write(formula + "\n")

    save_pickle(node_dict, osp.join(args.output_root, "node_dict.pkl"))
    write_jsonl(records, osp.join(metadata_dir, "problems.jsonl"))
    write_json(rejects, osp.join(metadata_dir, "rejected_problems.json"))
    write_json(
        {
            "dataset_dir": osp.abspath(args.dataset_dir),
            "nndata_dir": osp.abspath(nndata_dir),
            "total_files_seen": total_files,
            "num_problems": len(records),
            "num_rejected": len(rejects),
            "reject_reason_counts": dict(reject_reason_counts),
            "num_statements": len(statements),
            "vocab_size": len(node_dict),
            "split_counts": {k: len(v) for k, v in split_records.items()},
            "examples": {
                **{k: len(v) for k, v in split_examples.items()},
                "valid_all": len(split_examples["valid"]),
                "test_all": len(split_examples["test"]),
            },
            "candidate_pool_size_stats": {
                "train_mean": round(sum(r["num_premises"] for r in train_records) / max(1, len(train_records)), 2),
                "valid_mean": round(sum(r["num_premises"] for r in valid_records) / max(1, len(valid_records)), 2),
                "test_mean": round(sum(r["num_premises"] for r in test_records) / max(1, len(test_records)), 2),
            },
            "binary_protocol": {
                "split_unit": "theorem",
                "theorem_disjoint": True,
                "training_negative_policy": (
                    "all_official_hard_negatives"
                    if args.neg_per_pos <= 0
                    else f"at_most_{args.neg_per_pos}_per_positive"
                ),
                "positive_weight": args.positive_weight,
                "checkpoint_selection": "validation_accuracy",
                "test_access": "once_after_checkpoint_selection",
            },
        },
        osp.join(metadata_dir, "prepare_summary.json"),
    )
    split_counts = {k: len(v) for k, v in split_records.items()}
    print(f"[prepare] problems={len(records)} statements={len(statements)} vocab={len(node_dict)}")
    print(f"[prepare] split_counts={split_counts}")
    print(f"[prepare] output_root={args.output_root}")


if __name__ == "__main__":
    main()
