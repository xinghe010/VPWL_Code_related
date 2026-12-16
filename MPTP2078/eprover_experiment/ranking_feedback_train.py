import argparse
import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch_geometric.loader import DataLoader

from lpwl_v72.dataset import FormulaGraphDataset
from lpwl_v72.model import PremiseSelectionModel
from lpwl_v72.utils import load_pickle

from .cascade_feedback import load_feedback_rows
from .common import (
    atomic_write_json,
    hash_payload,
    load_json_or_jsonl,
    set_seed,
    sha256_file,
)
from .feedback_train import build_statement_mapping
from .model_io import build_model, resolve_model_spec


def _normalize_base_row(row):
    if isinstance(row, dict):
        conjecture = row.get("conjecture", row.get("conj_name"))
        premise = row.get("premise", row.get("prem_name"))
        label = int(row["label"])
    else:
        conjecture, premise, label = row[:3]
        label = int(label)
    return [str(conjecture), str(premise), label, 0, 1.0]


def merge_full_training_corpus(base_train_json, feedback_json):
    base_rows = [_normalize_base_row(row) for row in load_json_or_jsonl(base_train_json)]
    feedback_rows = [list(row) for row in load_feedback_rows(feedback_json)]
    feedback_by_pair = {(row[0], row[1]): row for row in feedback_rows}

    combined = []
    overridden = 0
    for row in base_rows:
        pair = (row[0], row[1])
        if pair in feedback_by_pair:
            combined.append(feedback_by_pair.pop(pair))
            overridden += 1
        else:
            combined.append(row)
    combined.extend(feedback_by_pair.values())
    return combined, {
        "base_count": len(base_rows),
        "feedback_count": len(feedback_rows),
        "feedback_overrode_base_pairs": overridden,
        "combined_count": len(combined),
        "label_counts": dict(sorted(Counter(int(row[2]) for row in combined).items())),
        "proof_used_count": sum(int(row[3]) for row in combined),
        "weighted_pair_count": sum(float(row[4]) != 1.0 for row in combined),
    }


class TrainingMetadataDataset(Dataset):
    def __init__(self, graph_dataset, rows):
        if len(graph_dataset) != len(rows):
            raise RuntimeError(
                f"graph/metadata count mismatch: {len(graph_dataset)} != {len(rows)}"
            )
        self.graph_dataset = graph_dataset
        self.rows = rows
        group_ids = {}
        self.group_id = []
        for conjecture, _, _, _, _ in rows:
            if conjecture not in group_ids:
                group_ids[conjecture] = len(group_ids)
            self.group_id.append(group_ids[conjecture])

    def __len__(self):
        return len(self.graph_dataset)

    def __getitem__(self, index):
        data = self.graph_dataset[index].clone()
        _, _, _, proof_used, pair_weight = self.rows[index]
        data.group_id = torch.tensor([self.group_id[index]], dtype=torch.long)
        data.proof_used = torch.tensor([int(proof_used)], dtype=torch.long)
        data.pair_weight = torch.tensor([float(pair_weight)], dtype=torch.float)
        return data


def pairwise_ranking_loss(logits, labels, group_ids, pair_weights=None, margin=0.2):
    scores = logits[:, 1] - logits[:, 0]
    losses = []
    rankable_groups = 0
    for group_id in torch.unique(group_ids):
        mask = group_ids == group_id
        group_scores = scores[mask]
        group_labels = labels[mask]
        group_weights = pair_weights[mask] if pair_weights is not None else None
        positive = torch.nonzero(group_labels == 1, as_tuple=False).flatten()
        negative = torch.nonzero(group_labels == 0, as_tuple=False).flatten()
        if positive.numel() == 0 or negative.numel() == 0:
            continue
        rankable_groups += 1
        positive_scores = group_scores[positive].unsqueeze(1)
        negative_scores = group_scores[negative].unsqueeze(0)
        loss = torch.clamp(margin - (positive_scores - negative_scores), min=0.0)
        if group_weights is not None:
            loss = loss * group_weights[positive].unsqueeze(1)
        losses.append(loss.mean())
    if not losses:
        return logits.new_tensor(0.0), 0
    return torch.stack(losses).mean(), rankable_groups


def _run_epoch(
    loader,
    model,
    device,
    optimizer=None,
    ranking_weight=0.2,
    ranking_margin=0.2,
):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_ce = 0.0
    total_rank = 0.0
    total_correct = 0
    total = 0
    rankable_batches = 0
    rankable_groups = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            model(batch)
            logits = model.last_logits
            weights = batch.pair_weight.view(-1)
            ce = F.cross_entropy(logits, batch.y, reduction="none")
            ce = (ce * weights).mean()
            rank, groups = pairwise_ranking_loss(
                logits,
                batch.y,
                batch.group_id.view(-1),
                weights,
                margin=ranking_margin,
            )
            loss = ce + ranking_weight * rank
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            batch_size = int(batch.num_graphs)
            total_loss += float(loss.item()) * batch_size
            total_ce += float(ce.item()) * batch_size
            total_rank += float(rank.item()) * batch_size
            total_correct += int(model.corrects)
            total += batch_size
            rankable_groups += groups
            rankable_batches += int(groups > 0)
    return {
        "loss": total_loss / max(1, total),
        "ce_loss": total_ce / max(1, total),
        "ranking_loss": total_rank / max(1, total),
        "acc": total_correct / max(1, total),
        "n": total,
        "rankable_batches": rankable_batches,
        "rankable_groups": rankable_groups,
    }


def _cpu_state_dict(model):
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }


def _fresh_model(spec, device):
    config = spec["config"]
    return PremiseSelectionModel(
        vocab=config["vocab"],
        hidden=config["hidden"],
        layers=config["layers"],
        n_edge_types=7,
        n_rules=config["n_rules"],
        dropout=config["dropout"],
        use_cross_attn=True,
        use_edge_type=True,
        use_node_rule=True,
        use_rule_w=True,
        type_dim=config["type_dim"],
    ).to(device)


def train_ranking_feedback(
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
    lr=1e-3,
    weight_decay=1e-4,
    lr_step=50,
    lr_gamma=0.5,
    ranking_weight=0.2,
    ranking_margin=0.2,
    seed=42,
    device="cuda",
    num_workers=0,
    variable_policy="auto",
    dropout=None,
    reset_model=False,
):
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if ranking_weight < 0 or ranking_margin < 0:
        raise ValueError("ranking loss parameters must be non-negative")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_checkpoint = Path(output_checkpoint)
    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    data_root = Path(data_root)
    base_train_json = data_root / "train" / "raw" / "train.json"
    base_valid_json = data_root / "valid" / "raw" / "valid.json"
    if not base_train_json.is_file() or not base_valid_json.is_file():
        raise RuntimeError("binary data root must contain frozen train and valid splits")

    combined_rows, sample_stats = merge_full_training_corpus(
        base_train_json, feedback_json
    )
    validation_rows = [
        _normalize_base_row(row) for row in load_json_or_jsonl(base_valid_json)
    ]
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
            "rows": combined_rows,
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
    atomic_write_json([row[:3] for row in combined_rows], train_raw / "train.json")
    if not (valid_raw / "valid.json").is_file():
        shutil.copy2(base_valid_json, valid_raw / "valid.json")
    elif sha256_file(valid_raw / "valid.json") != sha256_file(base_valid_json):
        raise RuntimeError("shared validation cache contains a different raw split")

    train_graphs = FormulaGraphDataset(
        train_root,
        split_name="train",
        statements=statements,
        node_dict=node_dict,
        rename=False,
        cache_tag=f"cascade_rank_{train_cache_id}",
        strict_parse=True,
        variable_policy=spec["config"]["variable_policy"],
    )
    valid_graphs = FormulaGraphDataset(
        valid_root,
        split_name="valid",
        statements=statements,
        node_dict=node_dict,
        rename=False,
        cache_tag=f"cascade_rank_valid_{valid_cache_id}",
        strict_parse=True,
        variable_policy=spec["config"]["variable_policy"],
    )
    train_dataset = TrainingMetadataDataset(train_graphs, combined_rows)
    valid_dataset = TrainingMetadataDataset(valid_graphs, validation_rows)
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
    model = (
        _fresh_model(spec, resolved_device)
        if reset_model
        else build_model(spec, resolved_device)
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=max(1, lr_step), gamma=lr_gamma
    )
    baseline_valid = _run_epoch(
        valid_loader,
        model,
        resolved_device,
        ranking_weight=ranking_weight,
        ranking_margin=ranking_margin,
    )
    history = []
    best_validation_acc = -1.0
    best_epoch = None
    best_state = None
    log_path = output_dir / "ranking_feedback_train.log"
    log_path.write_text("", encoding="utf-8")
    for epoch in range(1, epochs + 1):
        started = time.time()
        train_result = _run_epoch(
            train_loader,
            model,
            resolved_device,
            optimizer,
            ranking_weight=ranking_weight,
            ranking_margin=ranking_margin,
        )
        valid_result = _run_epoch(
            valid_loader,
            model,
            resolved_device,
            ranking_weight=ranking_weight,
            ranking_margin=ranking_margin,
        )
        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        record = {
            "epoch": epoch,
            "train": train_result,
            "valid": valid_result,
            "lr": current_lr,
            "elapsed_seconds": time.time() - started,
        }
        history.append(record)
        message = (
            f"[ranking feedback ep {epoch:03d}/{epochs}] "
            f"train_loss={train_result['loss']:.4f} "
            f"ce={train_result['ce_loss']:.4f} rank={train_result['ranking_loss']:.4f} "
            f"train_acc={train_result['acc']:.4f} "
            f"valid_acc={valid_result['acc']:.4f} "
            f"rankable_batches={train_result['rankable_batches']} "
            f"lr={current_lr:.3e} time={record['elapsed_seconds']:.1f}s"
        )
        print(message, flush=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(message + "\n")
        if valid_result["acc"] > best_validation_acc:
            best_validation_acc = valid_result["acc"]
            best_epoch = epoch
            best_state = _cpu_state_dict(model)

    if best_state is None:
        raise RuntimeError("training completed without a validation-selected checkpoint")
    temp_checkpoint = output_checkpoint.with_suffix(output_checkpoint.suffix + ".tmp")
    torch.save(best_state, temp_checkpoint)
    os.replace(temp_checkpoint, output_checkpoint)
    model.load_state_dict(best_state)
    selected_valid = _run_epoch(
        valid_loader,
        model,
        resolved_device,
        ranking_weight=ranking_weight,
        ranking_margin=ranking_margin,
    )
    summary = {
        "schema_version": 2,
        "purpose": "historical cascade feedback training with ATP-oriented ranking loss",
        "loss": "weighted cross entropy + ranking_weight * pairwise margin ranking loss",
        "selection_policy": "maximum frozen binary-validation accuracy; E Prover outcomes are not checkpoint selectors",
        "init_mode": "fresh random initialization" if reset_model else "warm start",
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
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "lr_step": int(lr_step),
        "lr_gamma": float(lr_gamma),
        "ranking_weight": float(ranking_weight),
        "ranking_margin": float(ranking_margin),
        "seed": int(seed),
        "best_epoch": best_epoch,
        "best_validation_acc": best_validation_acc,
        "baseline_validation": baseline_valid,
        "selected_validation": selected_valid,
        "added_chainy_statements": added_statements,
        "statement_name_conflicts_using_base_version": statement_conflicts,
        "history": history,
    }
    atomic_write_json(summary, output_dir / "ranking_feedback_train_summary.json")
    print(
        f"[ranking feedback done] checkpoint={output_checkpoint} "
        f"best_epoch={best_epoch} best_val={best_validation_acc:.6f}",
        flush=True,
    )
    return summary


def build_parser():
    parser = argparse.ArgumentParser(
        description="Train LPWL on full base data plus weighted cascade proof feedback."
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
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lr-step", type=int, default=50)
    parser.add_argument("--lr-gamma", type=float, default=0.5)
    parser.add_argument("--ranking-weight", type=float, default=0.2)
    parser.add_argument("--ranking-margin", type=float, default=0.2)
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
    parser.add_argument("--reset-model", action="store_true")
    return parser


def main():
    args = build_parser().parse_args()
    train_ranking_feedback(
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
        lr_step=args.lr_step,
        lr_gamma=args.lr_gamma,
        ranking_weight=args.ranking_weight,
        ranking_margin=args.ranking_margin,
        seed=args.seed,
        device=args.device,
        num_workers=args.num_workers,
        variable_policy=args.variable_policy,
        dropout=args.dropout,
        reset_model=args.reset_model,
    )


if __name__ == "__main__":
    main()
