import argparse
import hashlib
import json
import os
import os.path as osp
import random

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from .dataset import FormulaGraphDataset
from .model import PremiseSelectionModel
from .samplers import ConjectureBatchSampler
from .statistics_utils import (
    binary_metrics,
    grouped_bootstrap_ci,
    ranking_metrics,
)
from .trainer import fit
from .utils import Statements, load_pickle


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_split_path(data_root, split_name):
    candidates = (
        osp.join(data_root, split_name, "raw", f"{split_name}.json"),
        osp.join(data_root, f"{split_name}.json"),
    )
    for path in candidates:
        if osp.isfile(path):
            return path
    raise FileNotFoundError(f"cannot resolve split {split_name}: {candidates}")


def _load_checkpoint(model, path, witness_backend):
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    state_dict = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as error:
        raise RuntimeError(
            "The final LPWL architecture only accepts a checkpoint produced by "
            "the same code and backend. Historical V7-2 checkpoints are baselines, "
            "not valid warm starts for the final model."
        ) from error
    print(f"[checkpoint] strict final-model load ({witness_backend}): {path}")


def _loader_kwargs(args):
    kwargs = {
        "follow_batch": ["x_s", "x_t"],
        "num_workers": args.num_workers,
        "pin_memory": args.pin_memory,
    }
    if args.num_workers > 0:
        kwargs["persistent_workers"] = args.persistent_workers
    return kwargs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_root", type=str, default=os.environ.get("DATA_ROOT", "./dataset")
    )
    parser.add_argument("--statements_file", type=str, default="statements")
    parser.add_argument("--conjecture_statements_file", type=str, default="")
    parser.add_argument("--node_dict_file", type=str, default="node_dict.pkl")
    parser.add_argument("--train_split", type=str, default="train")
    parser.add_argument("--valid_split", type=str, default="valid")
    parser.add_argument("--test_split", type=str, default="test")
    parser.add_argument("--results_dir", type=str, default="./results")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--lr_step", type=int, default=15)
    parser.add_argument("--lr_gamma", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rename", action="store_true")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--type_dim", type=int, default=16)
    parser.add_argument("--n_rules", type=int, default=8)
    parser.add_argument(
        "--witness_backend",
        choices=["explicit", "exact_join", "none"],
        default="exact_join",
    )
    parser.add_argument(
        "--legacy_variable_names",
        action="store_true",
        help="Disable standardization-apart in exact_join for diagnostic comparison only.",
    )
    parser.add_argument("--audit_join_runtime", action="store_true")
    parser.add_argument(
        "--no_relation_attention",
        "--no_cross_attn",
        dest="no_relation_attention",
        action="store_true",
    )
    parser.add_argument("--no_edge_type", action="store_true")
    parser.add_argument("--no_node_rule", action="store_true")
    parser.add_argument("--no_rule_w", action="store_true")
    parser.add_argument("--no_literal_pool", action="store_true")
    parser.add_argument(
        "--disabled_relations",
        nargs="*",
        default=[],
        help="Relation names to remove for controlled ablations.",
    )
    parser.add_argument(
        "--task", choices=["classification", "ranking"],
        default="classification",
    )
    parser.add_argument("--ranking_weight", type=float, default=None)
    parser.add_argument("--ranking_margin", type=float, default=0.2)
    parser.add_argument("--group_batching", action="store_true")
    parser.add_argument(
        "--selection_metric", choices=["acc", "mrr", "ndcg"], default=None
    )
    parser.add_argument(
        "--ranking_ks", nargs="+", type=int,
        default=[32, 64, 128, 256, 512, 1024],
    )
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--init_checkpoint", type=str, default="")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--pin_memory", action="store_true")
    parser.add_argument("--persistent_workers", action="store_true")
    parser.add_argument("--tag", type=str, default="deepmath_formula_exact_join")
    parser.add_argument("--allow_parse_skips", action="store_true")
    parser.add_argument("--protocol_manifest", type=str, default="")
    args = parser.parse_args()

    if args.ranking_weight is None:
        args.ranking_weight = 0.0 if args.task == "classification" else 0.2
    if args.selection_metric is None:
        args.selection_metric = "acc" if args.task == "classification" else "mrr"
    if args.task == "ranking":
        args.group_batching = True
    if args.task == "classification" and args.ranking_weight != 0:
        raise ValueError(
            "classification protocol requires --ranking_weight 0; use "
            "--task ranking for the ATP-oriented objective"
        )

    if args.ranking_weight > 0 and not args.group_batching:
        print(
            "[warning] ranking loss is enabled without group batching; "
            "many mini-batches may contain no positive/negative pair."
        )

    set_seed(args.seed)
    os.makedirs(args.results_dir, exist_ok=True)

    statements_path = osp.join(args.data_root, args.statements_file)
    statements = Statements(statements_path)
    conjecture_statements_path = (
        osp.join(args.data_root, args.conjecture_statements_file)
        if args.conjecture_statements_file
        else statements_path
    )
    conjecture_statements = Statements(conjecture_statements_path)
    node_dict_path = osp.join(args.data_root, args.node_dict_file)
    node_dict = load_pickle(node_dict_path)
    source_paths = {
        "statements": statements_path,
        "conjecture_statements": conjecture_statements_path,
        "node_dict": node_dict_path,
        **{
            f"split_{split}": resolve_split_path(args.data_root, split)
            for split in (args.train_split, args.valid_split, args.test_split)
        },
    }
    source_hashes = {name: sha256_file(path) for name, path in source_paths.items()}
    cache_fingerprint = hashlib.sha256(
        "|".join(source_hashes[name] for name in sorted(source_hashes)).encode("ascii")
    ).hexdigest()[:16]
    print(
        f"[data] {len(statements)} premise statements from {statements_path}, "
        f"{len(conjecture_statements)} conjecture statements from "
        f"{conjecture_statements_path}, "
        f"vocab={len(node_dict)}"
    )

    dataset_kwargs = {
        "statements": statements,
        "conjecture_statements": conjecture_statements,
        "node_dict": node_dict,
        "rename": args.rename,
        "witness_backend": args.witness_backend,
        "standardize_apart": not args.legacy_variable_names,
        "cache_tag": (
            f"{args.statements_file}__"
            f"{args.conjecture_statements_file or args.statements_file}__"
            f"{args.node_dict_file}__{cache_fingerprint}"
        ),
        "disabled_relations": args.disabled_relations,
        "strict_parsing": not args.allow_parse_skips,
    }
    train_ds = FormulaGraphDataset(
        osp.join(args.data_root, args.train_split),
        split_name=args.train_split,
        **dataset_kwargs,
    )
    valid_ds = FormulaGraphDataset(
        osp.join(args.data_root, args.valid_split),
        split_name=args.valid_split,
        **dataset_kwargs,
    )
    test_ds = FormulaGraphDataset(
        osp.join(args.data_root, args.test_split),
        split_name=args.test_split,
        **dataset_kwargs,
    )
    print(
        f"[data] train={len(train_ds)} valid={len(valid_ds)} test={len(test_ds)}"
    )

    loader_kwargs = _loader_kwargs(args)
    if args.group_batching:
        train_loader = DataLoader(
            train_ds,
            batch_sampler=ConjectureBatchSampler(
                train_ds,
                batch_size=args.batch_size,
                shuffle=True,
                seed=args.seed,
            ),
            **loader_kwargs,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            **loader_kwargs,
        )
    valid_loader = DataLoader(
        valid_ds, batch_size=args.batch_size, **loader_kwargs
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, **loader_kwargs
    )

    device = torch.device(args.device)
    model = PremiseSelectionModel(
        vocab=len(node_dict),
        hidden=args.hidden,
        layers=args.layers,
        n_edge_types=7,
        n_rules=args.n_rules,
        dropout=args.dropout,
        use_cross_attn=not args.no_relation_attention,
        use_edge_type=not args.no_edge_type,
        use_node_rule=not args.no_node_rule,
        use_rule_w=not args.no_rule_w,
        type_dim=args.type_dim,
        witness_backend=args.witness_backend,
        audit_join=args.audit_join_runtime,
        use_literal_pool=not args.no_literal_pool,
    )
    if args.init_checkpoint:
        _load_checkpoint(model, args.init_checkpoint, args.witness_backend)
    model = model.to(device)

    num_params = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"[model] params={num_params / 1e6:.2f}M hidden={args.hidden} "
        f"layers={args.layers} backend={args.witness_backend}"
    )
    print(
        f"[model] relation_attention={not args.no_relation_attention} "
        f"edge_type={not args.no_edge_type} "
        f"literal_pool={not args.no_literal_pool} "
        f"standardize_apart={not args.legacy_variable_names}"
    )
    print(f"[model] disabled_relations={args.disabled_relations}")
    print(
        f"[train] ranking_weight={args.ranking_weight} "
        f"group_batching={args.group_batching} "
        f"selection_metric={args.selection_metric}"
    )

    result = fit(
        model,
        train_loader,
        valid_loader,
        test_loader,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        lr_step=args.lr_step,
        lr_gamma=args.lr_gamma,
        ranking_weight=args.ranking_weight,
        ranking_margin=args.ranking_margin,
        selection_metric=args.selection_metric,
        log_path=osp.join(args.results_dir, f"{args.tag}.log"),
        ckpt_path=osp.join(args.results_dir, f"{args.tag}.pt"),
    )

    final = result["final_test"]
    binary = binary_metrics(
        final["y_true"], final["y_pred"], final["scores"]
    )
    ranking = ranking_metrics(
        final["y_true"],
        final["scores"],
        final["group_ids"],
        ks=args.ranking_ks,
    )
    confidence = (
        grouped_bootstrap_ci(
            final["y_true"],
            final["y_pred"],
            final["scores"],
            final["group_ids"],
            ks=args.ranking_ks,
            n_boot=args.bootstrap,
            seed=args.seed,
        )
        if args.bootstrap > 0
        else {}
    )
    summary = {
        "variant": args.tag,
        "args": vars(args),
        "best_val": result["best_val"],
        "best_epoch": result["best_epoch"],
        "selection_metric": result["selection_metric"],
        "best_selection_value": result["best_selection_value"],
        "final_test": {**binary, "loss": final["loss"]},
        "ranking": ranking,
        "bootstrap_ci": confidence,
        "bootstrap_unit": "conjecture_group",
        "history": result["history"],
        "test_evaluations": result["test_evaluations"],
        "source_files": {
            name: {"path": osp.abspath(source_paths[name]), "sha256": digest}
            for name, digest in source_hashes.items()
        },
        "processed_cache_fingerprint": cache_fingerprint,
    }
    test_split_path = resolve_split_path(args.data_root, args.test_split)
    summary["test_split"] = {
        "path": osp.abspath(test_split_path),
        "sha256": sha256_file(test_split_path),
    }
    if args.protocol_manifest:
        summary["protocol_manifest"] = {
            "path": osp.abspath(args.protocol_manifest),
            "sha256": sha256_file(args.protocol_manifest),
        }
    if args.witness_backend == "exact_join" and args.audit_join_runtime:
        summary["last_batch_join_audit"] = model.align.last_audit

    summary_path = osp.join(args.results_dir, f"{args.tag}_summary.json")
    predictions_path = osp.join(args.results_dir, f"{args.tag}_preds.json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    with open(predictions_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "y_true": final["y_true"],
                "y_pred": final["y_pred"],
                "scores": final["scores"],
                "group_ids": final["group_ids"],
                "raw_example_ids": final.get("raw_example_ids", []),
                "test_split_sha256": summary["test_split"]["sha256"],
                "test_split_path": summary["test_split"]["path"],
                "test_evaluations": result["test_evaluations"],
                "protocol_manifest_sha256": (
                    summary.get("protocol_manifest", {}).get("sha256")
                ),
            },
            handle,
        )

    print(
        f"\n[done] {args.tag} best_val_acc={result['best_val']:.4f} "
        f"best_{result['selection_metric']}={result['best_selection_value']:.4f} "
        f"test_acc={binary['acc']:.4f} test_f1={binary['f1']:.4f}"
    )
    print("[metrics] binary")
    for key in (
        "acc",
        "precision",
        "recall",
        "specificity",
        "f1",
        "balanced_acc",
        "mcc",
        "auc_roc",
        "average_precision",
    ):
        value = binary.get(key)
        if value is not None:
            print(f"  {key}: {value:.4f}")
    print("[metrics] ranking")
    for key, value in ranking.items():
        if key != "groups":
            print(f"  {key}: {value:.4f}")
    print(f"  groups: {ranking['groups']}")
    if confidence:
        print("[metrics] bootstrap 95% CI")
        for key, interval in confidence.items():
            print(
                f"  {key}: [{interval['low']:.4f}, {interval['high']:.4f}]"
            )
    print(f"[saved] {summary_path}")
    print(f"[saved] {predictions_path}")


if __name__ == "__main__":
    main()
