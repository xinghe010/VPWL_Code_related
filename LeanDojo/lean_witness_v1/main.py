import argparse
import json
import os
import os.path as osp
import random

import torch
from torch_geometric.loader import DataLoader

from .dataset import GroupBatchSampler, LeanStatePremiseDataset, LeanTexts
from .io import load_pickle
from .lean_witness_feature import REL_NAMES
from .model import PremiseSelectionModel
from .statistics_utils import binary_metrics, bootstrap_ci, ranking_metrics
from .trainer import fit


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--train_split", type=str, default="train")
    parser.add_argument("--valid_split", type=str, default="valid")
    parser.add_argument("--test_split", type=str, default="test")
    parser.add_argument("--results_dir", type=str, default="./results")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--lr_step", type=int, default=10)
    parser.add_argument("--lr_gamma", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rename", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--type_dim", type=int, default=16)
    parser.add_argument("--n_rules", type=int, default=8)
    parser.add_argument("--witness_backend", choices=["none", "explicit", "factorized"], default="factorized")
    parser.add_argument("--factor_rank", type=int, default=32)
    parser.add_argument("--disable_relations", nargs="*", choices=REL_NAMES, default=[])
    parser.add_argument("--no_factor_relation_gate", action="store_true")
    parser.add_argument("--factor_raw_dot", action="store_true")
    parser.add_argument("--factor_one_way", action="store_true")
    parser.add_argument("--keep_full_cross_attn", action="store_true")
    parser.add_argument("--no_reuse_encodings", action="store_true")
    parser.add_argument("--no_cross_attn", action="store_true")
    parser.add_argument("--no_edge_type", action="store_true")
    parser.add_argument("--no_node_rule", action="store_true")
    parser.add_argument("--no_rule_w", action="store_true")
    parser.add_argument("--ranking_weight", type=float, default=0.2)
    parser.add_argument("--ranking_margin", type=float, default=0.2)
    parser.add_argument(
        "--ranking_loss",
        choices=["margin", "listwise", "none"],
        default="margin",
    )
    parser.add_argument("--listwise_temperature", type=float, default=1.0)
    parser.add_argument(
        "--group_batch_size",
        type=int,
        default=64,
        help="Maximum examples per train batch when listwise loss is used; groups are never split.",
    )
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--eval_batch_size", type=int, default=0,
                        help="Validation/test batch size; 0 uses --batch_size.")
    parser.add_argument("--no_pin_memory", action="store_true")
    parser.add_argument(
        "--graph_cache_size",
        type=int,
        default=20000,
        help="Maximum encoded formulas cached by each dataset worker; 0 means unbounded.",
    )
    parser.add_argument("--test_every", type=int, default=0,
                        help="Run test during training every N epochs; 0 evaluates test only once at the end.")
    parser.add_argument("--patience", type=int, default=0,
                        help="Stop after this many non-improving validation epochs; 0 disables early stopping.")
    parser.add_argument("--resume", action="store_true",
                        help="Resume this tag from its per-epoch training state when available.")
    parser.add_argument("--ranking_ks", nargs="+", type=int, default=[1, 10, 32])
    parser.add_argument("--tag", type=str, default="lean_witness_v1")
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.results_dir, exist_ok=True)

    texts = LeanTexts(osp.join(args.data_root, "texts.json"))
    node_dict = load_pickle(osp.join(args.data_root, "node_dict.pkl"))
    print(f"[data] texts={len(texts)} vocab={len(node_dict)}")

    train_ds = LeanStatePremiseDataset(
        osp.join(args.data_root, args.train_split),
        split_name=args.train_split,
        texts=texts,
        node_dict=node_dict,
        rename=args.rename,
        witness_backend=args.witness_backend,
        graph_cache_size=args.graph_cache_size,
    )
    valid_ds = LeanStatePremiseDataset(
        osp.join(args.data_root, args.valid_split),
        split_name=args.valid_split,
        texts=texts,
        node_dict=node_dict,
        rename=args.rename,
        witness_backend=args.witness_backend,
        graph_cache_size=args.graph_cache_size,
    )
    test_ds = LeanStatePremiseDataset(
        osp.join(args.data_root, args.test_split),
        split_name=args.test_split,
        texts=texts,
        node_dict=node_dict,
        rename=args.rename,
        witness_backend=args.witness_backend,
        graph_cache_size=args.graph_cache_size,
    )
    print(f"[data] train={len(train_ds)} valid={len(valid_ds)} test={len(test_ds)}")

    follow = ["x_s", "x_t"]
    loader_kwargs = {
        "follow_batch": follow,
        "num_workers": args.num_workers,
        "pin_memory": not args.no_pin_memory,
        "persistent_workers": args.num_workers > 0,
    }
    eval_batch_size = args.eval_batch_size or args.batch_size
    if args.ranking_loss != "none" and args.ranking_weight > 0:
        train_batch_sampler = GroupBatchSampler(
            train_ds,
            max_examples=args.group_batch_size,
            shuffle=True,
            seed=args.seed,
        )
        train_loader = DataLoader(train_ds, batch_sampler=train_batch_sampler, **loader_kwargs)
        train_batch_description = f"group-complete<={args.group_batch_size}"
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            **loader_kwargs,
        )
        train_batch_description = str(args.batch_size)
    valid_loader = DataLoader(valid_ds, batch_size=eval_batch_size, **loader_kwargs)
    test_loader = DataLoader(test_ds, batch_size=eval_batch_size, **loader_kwargs)

    device = torch.device(args.device)
    use_cross_attn = not args.no_cross_attn
    if args.witness_backend == "factorized" and not args.keep_full_cross_attn:
        use_cross_attn = False
    reuse_encodings = args.witness_backend in {"none", "factorized"} and not args.no_reuse_encodings
    print(
        f"[model] witness_backend={args.witness_backend} cross_attn={use_cross_attn} "
        f"reuse_encodings={reuse_encodings} amp={args.amp} workers={args.num_workers} "
        f"train_batch={train_batch_description} eval_batch={eval_batch_size} "
        f"ranking_loss={args.ranking_loss}"
    )
    model = PremiseSelectionModel(
        vocab=len(node_dict),
        hidden=args.hidden,
        layers=args.layers,
        n_edge_types=6,
        n_rules=args.n_rules,
        dropout=args.dropout,
        use_cross_attn=use_cross_attn,
        use_edge_type=not args.no_edge_type,
        use_node_rule=not args.no_node_rule,
        use_rule_w=not args.no_rule_w,
        type_dim=args.type_dim,
        witness_backend=args.witness_backend,
        factor_rank=args.factor_rank,
        reuse_encodings=reuse_encodings,
        disabled_relations=args.disable_relations,
        factor_use_relation_gate=not args.no_factor_relation_gate,
        factor_use_raw_dot=args.factor_raw_dot,
        factor_bidirectional=not args.factor_one_way,
    ).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameter_count = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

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
        ranking_loss=args.ranking_loss,
        listwise_temperature=args.listwise_temperature,
        amp=args.amp,
        test_every=args.test_every,
        log_path=osp.join(args.results_dir, f"{args.tag}.log"),
        ckpt_path=osp.join(args.results_dir, f"{args.tag}.pt"),
        state_path=osp.join(args.results_dir, f"{args.tag}_train_state.pt"),
        resume=args.resume,
        patience=args.patience,
    )

    final = result["final_test"]
    bm = binary_metrics(final["y_true"], final["y_pred"], final["scores"])
    ci = bootstrap_ci(final["y_true"], final["y_pred"], final["scores"], n_boot=args.bootstrap, seed=args.seed) if args.bootstrap > 0 else {}
    rank = {}
    if final.get("group_ids"):
        rank = ranking_metrics(
            final["y_true"],
            final["scores"],
            final["group_ids"],
            ks=args.ranking_ks,
            include_empty=True,
        )

    summary = {
        "variant": args.tag,
        "args": vars(args),
        "effective_config": {
            "cross_attn": use_cross_attn,
            "reuse_encodings": reuse_encodings,
            "train_batch_size": train_batch_description,
            "eval_batch_size": eval_batch_size,
            "ranking_loss": args.ranking_loss,
            "listwise_temperature": args.listwise_temperature,
            "graph_cache_size": args.graph_cache_size,
            "disabled_relations": args.disable_relations,
            "factor_use_relation_gate": not args.no_factor_relation_gate,
            "factor_use_raw_dot": args.factor_raw_dot,
            "factor_bidirectional": not args.factor_one_way,
        },
        "parameter_count": parameter_count,
        "trainable_parameter_count": trainable_parameter_count,
        "peak_gpu_memory_mb": (
            torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            if device.type == "cuda"
            else None
        ),
        "best_val": result["best_val"],
        "best_val_metric": result.get("best_val_metric", "acc"),
        "best_epoch": result["best_epoch"],
        "final_test": {**bm, "loss": final["loss"]},
        "ranking": rank,
        "bootstrap_ci": ci,
        "history": result["history"],
    }
    with open(osp.join(args.results_dir, f"{args.tag}_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    with open(osp.join(args.results_dir, f"{args.tag}_preds.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "y_true": final["y_true"],
                "y_pred": final["y_pred"],
                "scores": final["scores"],
                "group_ids": final.get("group_ids", []),
            },
            handle,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\n[done] {args.tag} best_val={result['best_val']:.4f} test_acc={bm['acc']:.4f} test_f1={bm['f1']:.4f}")


if __name__ == "__main__":
    main()
