import argparse
import json
import math
import os
import random
import shutil
import time
from collections import Counter, OrderedDict
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

from lpwl_v72.dataset import FormulaGraphDataset
from lpwl_v72.utils import Statements, load_pickle

from .common import (
    atomic_write_json,
    hash_payload,
    load_json_or_jsonl,
    set_seed,
    sha256_file,
)
from .model_io import build_model, resolve_model_spec
from .mptp import normalize_formula_role, parse_problem


def _stratified_replay(base_triples, target_count, excluded_pairs, rng):
    by_label = {0: [], 1: []}
    for triple in base_triples:
        conjecture, premise, label = triple
        label = int(label)
        if (conjecture, premise) in excluded_pairs or label not in by_label:
            continue
        by_label[label].append([conjecture, premise, label])
    for values in by_label.values():
        rng.shuffle(values)
    per_label = int(math.ceil(target_count / 2.0))
    replay = by_label[0][:per_label] + by_label[1][:per_label]
    rng.shuffle(replay)
    return replay[:target_count]


def build_training_triples(feedback_payload, base_train_json, replay_ratio, seed):
    feedback = [
        [conjecture, premise, int(label)]
        for conjecture, premise, label in feedback_payload["triples"]
    ]
    feedback_pairs = {(item[0], item[1]) for item in feedback}
    base = load_json_or_jsonl(base_train_json)
    target_replay = int(round(len(feedback) * replay_ratio))
    replay = _stratified_replay(
        base,
        target_replay,
        excluded_pairs=feedback_pairs,
        rng=random.Random(seed),
    )
    combined = feedback + replay
    random.Random(seed + 1).shuffle(combined)
    return combined, {
        "feedback_count": len(feedback),
        "replay_count": len(replay),
        "combined_count": len(combined),
        "label_counts": dict(sorted(Counter(int(item[2]) for item in combined).items())),
    }


def build_statement_mapping(data_root, chainy_dir, test_problems):
    statements = OrderedDict(Statements(Path(data_root) / "statements"))
    problems = load_json_or_jsonl(test_problems)
    if isinstance(problems, dict):
        problems = list(problems)
    added = 0
    conflicts = []
    for problem_index, problem_name in enumerate(problems, start=1):
        problem = parse_problem(problem_name, chainy_dir)
        formulas = {problem.conjecture_name: problem.conjecture_formula, **problem.axioms}
        for name, formula in formulas.items():
            normalized = normalize_formula_role(formula)
            if name not in statements:
                statements[name] = normalized
                added += 1
            elif normalize_formula_role(statements[name]) != normalized:
                conflicts.append(name)
        if problem_index % 50 == 0 or problem_index == len(problems):
            print(
                f"[feedback data] parsed {problem_index}/{len(problems)} chainy problems",
                flush=True,
            )
    return statements, added, sorted(set(conflicts))


def _run_epoch(loader, model, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_correct = 0
    total = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss = model(batch)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += float(loss.item()) * batch.num_graphs
            total_correct += int(model.corrects)
            total += int(batch.num_graphs)
    return {
        "loss": total_loss / max(1, total),
        "acc": total_correct / max(1, total),
        "n": total,
    }


def _cpu_state_dict(model):
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }


def train_feedback(
    *,
    init_checkpoint,
    data_root,
    chainy_dir,
    test_problems,
    feedback_json,
    output_checkpoint,
    output_dir,
    cache_root=None,
    epochs=20,
    batch_size=32,
    lr=1e-4,
    weight_decay=1e-4,
    replay_ratio=2.0,
    seed=42,
    device="cuda",
    num_workers=0,
    variable_policy="auto",
    dropout=None,
):
    if epochs <= 0:
        raise ValueError("feedback epochs must be positive")
    if replay_ratio < 0:
        raise ValueError("replay ratio must be non-negative")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_checkpoint = Path(output_checkpoint)
    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    data_root = Path(data_root)
    base_train_json = data_root / "train" / "raw" / "train.json"
    base_valid_json = data_root / "valid" / "raw" / "valid.json"
    if not base_train_json.is_file() or not base_valid_json.is_file():
        raise RuntimeError("binary data root must contain frozen train and valid splits")

    feedback_payload = json.loads(Path(feedback_json).read_text(encoding="utf-8"))
    triples, sample_stats = build_training_triples(
        feedback_payload, base_train_json, replay_ratio, seed
    )
    if not triples:
        raise RuntimeError("feedback/replay training set is empty")
    statements, added_statements, statement_conflicts = build_statement_mapping(
        data_root, chainy_dir, test_problems
    )
    node_dict = load_pickle(data_root / "node_dict.pkl")
    spec = resolve_model_spec(
        init_checkpoint,
        len(node_dict),
        variable_policy=variable_policy,
        dropout=dropout,
    )
    cache_root = Path(cache_root) if cache_root else output_dir / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    train_cache_id = hash_payload(
        {
            "triples": triples,
            "variable_policy": spec["config"]["variable_policy"],
            "node_dict": sha256_file(data_root / "node_dict.pkl"),
        }
    )[:16]
    valid_cache_id = hash_payload(
        {
            "valid": sha256_file(base_valid_json),
            "variable_policy": spec["config"]["variable_policy"],
            "node_dict": sha256_file(data_root / "node_dict.pkl"),
        }
    )[:16]
    train_root = cache_root / f"train_{train_cache_id}" / "train"
    valid_root = cache_root / f"valid_{valid_cache_id}" / "valid"
    train_raw = train_root / "raw"
    valid_raw = valid_root / "raw"
    train_raw.mkdir(parents=True, exist_ok=True)
    valid_raw.mkdir(parents=True, exist_ok=True)
    atomic_write_json(triples, train_raw / "train.json")
    if not (valid_raw / "valid.json").is_file():
        shutil.copy2(base_valid_json, valid_raw / "valid.json")
    elif sha256_file(valid_raw / "valid.json") != sha256_file(base_valid_json):
        raise RuntimeError("shared validation cache contains a different raw split")
    train_dataset = FormulaGraphDataset(
        train_root,
        split_name="train",
        statements=statements,
        node_dict=node_dict,
        rename=False,
        cache_tag=f"feedback_{train_cache_id}",
        strict_parse=True,
        variable_policy=spec["config"]["variable_policy"],
    )
    valid_dataset = FormulaGraphDataset(
        valid_root,
        split_name="valid",
        statements=statements,
        node_dict=node_dict,
        rename=False,
        cache_tag=f"feedback_valid_{valid_cache_id}",
        strict_parse=True,
        variable_policy=spec["config"]["variable_policy"],
    )
    loader_args = {
        "batch_size": batch_size,
        "follow_batch": ["x_s", "x_t"],
        "num_workers": num_workers,
        "pin_memory": str(device).startswith("cuda"),
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_args)
    valid_loader = DataLoader(valid_dataset, shuffle=False, **loader_args)

    set_seed(seed)
    resolved_device = torch.device(device)
    model = build_model(spec, resolved_device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    step_size = max(1, epochs // 2)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=step_size, gamma=0.5
    )
    baseline_valid = _run_epoch(valid_loader, model, resolved_device)
    history = []
    log_path = output_dir / "feedback_train.log"
    log_path.write_text("", encoding="utf-8")
    for epoch in range(1, epochs + 1):
        started = time.time()
        train_result = _run_epoch(train_loader, model, resolved_device, optimizer)
        valid_result = _run_epoch(valid_loader, model, resolved_device)
        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        record = {
            "epoch": epoch,
            "train": train_result,
            "valid_monitor_only": valid_result,
            "lr": current_lr,
            "elapsed_seconds": time.time() - started,
        }
        history.append(record)
        message = (
            f"[feedback ep {epoch:03d}/{epochs}] "
            f"train_loss={train_result['loss']:.4f} train_acc={train_result['acc']:.4f} "
            f"valid_acc={valid_result['acc']:.4f} valid_loss={valid_result['loss']:.4f} "
            f"lr={current_lr:.3e} time={record['elapsed_seconds']:.1f}s"
        )
        print(message, flush=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(message + "\n")

    temp_checkpoint = output_checkpoint.with_suffix(output_checkpoint.suffix + ".tmp")
    torch.save(_cpu_state_dict(model), temp_checkpoint)
    os.replace(temp_checkpoint, output_checkpoint)
    final_valid = history[-1]["valid_monitor_only"]
    summary = {
        "schema_version": 1,
        "purpose": "fixed-budget ATP feedback update for the next proving round",
        "selection_policy": (
            "final fixed epoch; binary validation is monitoring only and E Prover "
            "test outcomes are never used for checkpoint selection"
        ),
        "init_checkpoint": spec["checkpoint"],
        "init_checkpoint_sha256": spec["checkpoint_sha256"],
        "output_checkpoint": str(output_checkpoint.resolve()),
        "output_checkpoint_sha256": sha256_file(output_checkpoint),
        "model_config": spec["config"],
        "feedback_json": str(Path(feedback_json).resolve()),
        "feedback_json_sha256": sha256_file(feedback_json),
        "sample_stats": sample_stats,
        "shared_cache_root": str(cache_root.resolve()),
        "train_cache_id": train_cache_id,
        "valid_cache_id": valid_cache_id,
        "replay_ratio": float(replay_ratio),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "seed": int(seed),
        "baseline_validation": baseline_valid,
        "final_validation_monitor": final_valid,
        "validation_acc_delta": final_valid["acc"] - baseline_valid["acc"],
        "added_chainy_statements": added_statements,
        "statement_name_conflicts_using_base_version": statement_conflicts,
        "history": history,
    }
    atomic_write_json(summary, output_dir / "feedback_train_summary.json")
    print(
        f"[feedback done] checkpoint={output_checkpoint} "
        f"valid_delta={summary['validation_acc_delta']:+.6f}",
        flush=True,
    )
    return summary


def build_parser():
    parser = argparse.ArgumentParser(
        description="Fine-tune the current LPWL checkpoint on proof feedback."
    )
    parser.add_argument("--init-checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--chainy-dir", required=True)
    parser.add_argument("--test-problems", required=True)
    parser.add_argument("--feedback-json", required=True)
    parser.add_argument("--output-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cache-root", default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--replay-ratio", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--variable-policy",
        choices=("auto", "legacy_index0", "shared_var_embedding"),
        default="auto",
    )
    parser.add_argument("--dropout", type=float, default=None)
    return parser


def main():
    args = build_parser().parse_args()
    train_feedback(
        init_checkpoint=args.init_checkpoint,
        data_root=args.data_root,
        chainy_dir=args.chainy_dir,
        test_problems=args.test_problems,
        feedback_json=args.feedback_json,
        output_checkpoint=args.output_checkpoint,
        output_dir=args.output_dir,
        cache_root=args.cache_root,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        replay_ratio=args.replay_ratio,
        seed=args.seed,
        device=args.device,
        num_workers=args.num_workers,
        variable_policy=args.variable_policy,
        dropout=args.dropout,
    )


if __name__ == "__main__":
    main()
