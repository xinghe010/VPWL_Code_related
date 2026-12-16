import argparse
import json
import os
import os.path as osp
import platform
import random
import sys

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from .ablation import (
    ABLATION_NAMES,
    apply_model_ablation,
    build_transform,
    model_options,
)
from .dataset import FormulaGraphDataset
from .metrics import binary_metrics
from .model import PremiseSelectionModel
from .protocol import (
    audit_data,
    enforce_audit,
    load_pairs,
    resolve_split_file,
    sha256_file,
    source_hashes,
)
from .trainer import fit
from .utils import Statements, load_pickle


FROZEN_METHOD_FILES = (
    "formula_parser.py",
    "graph.py",
    "unification_feature.py",
    "model.py",
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json(payload, path):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)


def verify_frozen_method(project_root, package_dir):
    manifest_path = osp.join(project_root, "FROZEN_METHOD_SHA256.json")
    with open(manifest_path, "r", encoding="utf-8") as handle:
        expected = json.load(handle)
    actual = {
        name: sha256_file(osp.join(package_dir, name))
        for name in FROZEN_METHOD_FILES
    }
    failures = [name for name in FROZEN_METHOD_FILES if actual[name] != expected[name]]
    if failures:
        raise RuntimeError(
            "frozen historical method files changed: " + ", ".join(failures)
        )
    return actual


def build_parser():
    parser = argparse.ArgumentParser(
        description="Frozen V7-2 LPWL binary-classification experiment"
    )
    parser.add_argument("--data_root", required=True)
    parser.add_argument(
        "--protocol",
        choices=(
            "legacy_v72",
            "atwgnns_mptp",
            "conjecture_disjoint",
            "custom",
        ),
        default="legacy_v72",
    )
    parser.add_argument("--provenance_manifest", default="")
    parser.add_argument("--require_atwgnns_provenance", action="store_true")
    parser.add_argument("--allow_protocol_mismatch", action="store_true")
    parser.add_argument("--allow_parse_skips", action="store_true")
    parser.add_argument("--results_dir", default="./results")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--lr_step", type=int, default=50)
    parser.add_argument("--lr_gamma", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--type_dim", type=int, default=16)
    parser.add_argument("--n_rules", type=int, default=8)
    parser.add_argument(
        "--ablation",
        choices=ABLATION_NAMES,
        default="full",
        help="controlled MPTP ablation; full preserves the frozen method",
    )
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument(
        "--validation_only",
        action="store_true",
        help=(
            "tuning mode: audit test provenance but never construct test graphs "
            "or evaluate the model on test examples"
        ),
    )
    parser.add_argument(
        "--variable_policy",
        choices=("auto", "legacy_index0", "shared_var_embedding"),
        default="auto",
    )
    parser.add_argument("--tag", default="lpwl_v72_frozen")
    return parser


def main():
    args = build_parser().parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    if args.num_workers < 0:
        raise ValueError("num_workers must be non-negative")
    if args.variable_policy == "auto":
        variable_policy = (
            "shared_var_embedding"
            if args.protocol == "atwgnns_mptp"
            else "legacy_index0"
        )
    else:
        variable_policy = args.variable_policy
    if args.protocol == "atwgnns_mptp" and variable_policy != "shared_var_embedding":
        raise RuntimeError(
            "atwgnns_mptp requires shared_var_embedding to match the paper's "
            "uniform VAR node representation"
        )

    package_dir = osp.dirname(osp.abspath(__file__))
    project_root = osp.dirname(package_dir)
    method_hashes = verify_frozen_method(project_root, package_dir)

    run_dir = osp.abspath(osp.join(args.results_dir, f"seed_{args.seed}"))
    os.makedirs(run_dir, exist_ok=True)
    audit = audit_data(
        args.data_root,
        profile=args.protocol,
        provenance_manifest=args.provenance_manifest,
    )
    save_json(audit, osp.join(run_dir, "protocol_manifest.json"))
    if not args.allow_protocol_mismatch:
        enforce_audit(
            audit,
            require_atwgnns_provenance=args.require_atwgnns_provenance,
        )

    set_seed(args.seed)
    statements = Statements(osp.join(args.data_root, "statements"))
    node_dict = load_pickle(osp.join(args.data_root, "node_dict.pkl"))
    print(
        f"[protocol] profile={args.protocol} structural_match={audit['structural_match']} "
        f"strict_atwgnns={audit['strict_atwgnns_comparable']}",
        flush=True,
    )
    print(
        f"[data] {len(statements)} statements, vocab={len(node_dict)}, "
        f"cache={audit['cache_tag']}",
        flush=True,
    )

    datasets = {}
    ablation_options = model_options(args.ablation)
    data_transform = build_transform(args.ablation)
    experiment_splits = (
        ("train", "valid") if args.validation_only
        else ("train", "valid", "test")
    )
    for split in experiment_splits:
        datasets[split] = FormulaGraphDataset(
            osp.join(args.data_root, split),
            split_name=split,
            statements=statements,
            node_dict=node_dict,
            rename=False,
            cache_tag=audit["cache_tag"] + "_" + variable_policy,
            strict_parse=not args.allow_parse_skips,
            variable_policy=variable_policy,
            transform=data_transform,
        )
        raw_count = audit["split_stats"][split]["count"]
        if len(datasets[split]) != raw_count and not args.allow_parse_skips:
            raise RuntimeError(
                f"{split}: processed {len(datasets[split])} != raw {raw_count}"
            )
    print(
        "[data] "
        + " ".join(f"{name}={len(dataset)}" for name, dataset in datasets.items()),
        flush=True,
    )

    follow_batch = ["x_s", "x_t"]
    loader_kwargs = {
        "batch_size": args.batch_size,
        "follow_batch": follow_batch,
        "num_workers": args.num_workers,
    }
    train_loader = DataLoader(datasets["train"], shuffle=True, **loader_kwargs)
    valid_loader = DataLoader(datasets["valid"], shuffle=False, **loader_kwargs)
    test_loader = None
    if not args.validation_only:
        test_loader = DataLoader(
            datasets["test"], shuffle=False, **loader_kwargs
        )

    device = torch.device(args.device)
    model = PremiseSelectionModel(
        vocab=len(node_dict),
        hidden=args.hidden,
        layers=args.layers,
        n_edge_types=7,
        n_rules=args.n_rules,
        dropout=args.dropout,
        use_cross_attn=ablation_options["use_cross_attn"],
        use_edge_type=ablation_options["use_edge_type"],
        use_node_rule=ablation_options["use_node_rule"],
        use_rule_w=ablation_options["use_rule_w"],
        type_dim=args.type_dim,
    )
    model = apply_model_ablation(model, args.ablation).to(device)
    num_parameters = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"[model] frozen_v72_lpwl params={num_parameters / 1e6:.2f}M "
        f"hidden={args.hidden} layers={args.layers}",
        flush=True,
    )
    print(
        "[model] six typed cross-formula relations + structured alignment + "
        f"literal witness pooling; ablation={args.ablation}",
        flush=True,
    )
    evaluation_message = (
        "validation-only tuning; test provenance is audited but no test graph/model evaluation occurs"
        if args.validation_only
        else "validation-ACC checkpoint selection; test is evaluated once"
    )
    print(f"[evaluation] {evaluation_message}", flush=True)

    log_path = osp.join(run_dir, "train.log")
    with open(log_path, "w", encoding="utf-8") as handle:
        handle.write("")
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
        log_path=log_path,
        ckpt_path=osp.join(run_dir, "best_validation_acc.pt"),
    )

    if audit["strict_atwgnns_comparable"]:
        comparability = "strict_atwgnns_same_data_protocol"
    elif args.protocol == "conjecture_disjoint":
        comparability = "unseen_conjecture_generalization_protocol"
    else:
        comparability = "historical_v72_only_external_atwgnns_reference"
    summary = {
        "model": "LPWL (frozen historical V7-2 implementation)",
        "ablation": args.ablation,
        "method_contract": {
            "representation": "original MPTP FOL formula graph",
            "clause_level_lifting": False,
            "exact_join_backend": False,
            "ranking_loss": False,
            "relations": [
                "exact_match",
                "same_predicate",
                "same_function",
                "unifiable",
                "complementary_literal",
                "same_scope",
            ],
            "equality_rewrite_encoding": (
                "compositional: typed equality-root structure plus "
                "unifiable equality-side/target-term edges"
            ),
            "cross_attention": ablation_options["use_cross_attn"],
            "structured_alignment": args.ablation not in {
                "no_structured_alignment",
                "no_cross_graph",
            },
            "literal_witness_pooling": args.ablation not in {
                "no_literal_pool",
                "no_cross_graph",
            },
            "loss": "binary cross entropy only",
            "variable_policy": variable_policy,
            "ablation": args.ablation,
            "ablation_model_options": ablation_options,
        },
        "comparability": comparability,
        "protocol_profile": args.protocol,
        "protocol_manifest": "protocol_manifest.json",
        "args": vars(args),
        "resolved_variable_policy": variable_policy,
        "command": [sys.executable, "-m", "lpwl_v72.main", *sys.argv[1:]],
        "best_validation_acc": result["best_val"],
        "best_epoch_zero_based": result["best_epoch"],
        "selection_metric": result["selection_metric"],
        "test_evaluations": result["test_evaluations"],
        "validation_only": args.validation_only,
        "final_test": None,
        "history": result["history"],
        "frozen_method_sha256": method_hashes,
        "all_source_sha256": source_hashes(package_dir),
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "device": str(device),
        },
    }
    final = result["final_test"]
    if final is not None:
        test_pairs = load_pairs(resolve_split_file(args.data_root, "test"))
        if len(test_pairs) != len(final["y_true"]):
            raise RuntimeError(
                "test prediction count does not match the audited raw test split"
            )
        raw_labels = [int(item[2]) for item in test_pairs]
        if raw_labels != [int(value) for value in final["y_true"]]:
            raise RuntimeError(
                "test prediction order does not match the audited raw test split"
            )
        metrics = binary_metrics(
            final["y_true"], final["y_pred"], final["scores"]
        )
        metrics["loss"] = final["loss"]
        summary["final_test"] = metrics
    save_json(summary, osp.join(run_dir, "summary.json"))
    if final is None:
        print(
            f"[done] seed={args.seed} tuning_only=true "
            f"best_val={result['best_val']:.4f} "
            f"best_epoch={result['best_epoch']} test_evaluations=0",
            flush=True,
        )
    else:
        save_json(
            {
                "test_split_sha256": audit["sha256"]["test"],
                "sample_index": list(range(len(final["y_true"]))),
                "conjecture": [str(item[0]) for item in test_pairs],
                "premise": [str(item[1]) for item in test_pairs],
                "y_true": final["y_true"],
                "y_pred": final["y_pred"],
                "positive_score": final["scores"],
            },
            osp.join(run_dir, "test_predictions.json"),
        )
        print(
            f"[done] seed={args.seed} best_val={result['best_val']:.4f} "
            f"best_epoch={result['best_epoch']} test_acc={metrics['acc']:.4f} "
            f"test_f1={metrics['f1']:.4f} test_auroc={metrics['auroc']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
