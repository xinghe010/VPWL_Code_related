import argparse
import gc
import hashlib
import json
import os
import os.path as osp
import platform
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from lpwl_v72.dataset import FormulaGraphDataset
from lpwl_v72.main import verify_frozen_method
from lpwl_v72.metrics import binary_metrics
from lpwl_v72.protocol import audit_data, enforce_audit, source_hashes
from lpwl_v72.unification_feature import REL_NAMES
from lpwl_v72.utils import Statements, load_pickle

from .compression import (
    SIMILARITY_RELATIONS,
    TensorizedDataset,
    build_or_load_compression_cache,
)
from .model import (
    JoinTensorPremiseSelectionModel,
    load_compatible_legacy_checkpoint,
)
from .reporting import save_json, write_reports


SCHEMA_VERSION = 1


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _atomic_torch_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = str(path) + ".tmp"
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _load_torch(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "MPTP2078 Exact Join-Tensor backend-equivalence and efficiency "
            "ablation"
        )
    )
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--output_dir", default="./results_join_tensor_seed42")
    parser.add_argument("--cache_dir", default="./join_tensor_cache")
    parser.add_argument(
        "--protocol",
        choices=("legacy_v72", "atwgnns_mptp", "custom"),
        default="legacy_v72",
    )
    parser.add_argument("--provenance_manifest", default="")
    parser.add_argument("--require_atwgnns_provenance", action="store_true")
    parser.add_argument("--allow_protocol_mismatch", action="store_true")
    parser.add_argument("--allow_parse_skips", action="store_true")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--lr_step", type=int, default=50)
    parser.add_argument("--lr_gamma", type=float, default=0.5)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--type_dim", type=int, default=16)
    parser.add_argument("--n_rules", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument(
        "--variable_policy",
        choices=("auto", "legacy_index0", "shared_var_embedding"),
        default="auto",
    )
    parser.add_argument("--legacy_checkpoint", default="")
    parser.add_argument("--profile_batches", type=int, default=30)
    parser.add_argument("--profile_warmup_batches", type=int, default=3)
    parser.add_argument("--profile_repeats", type=int, default=2)
    parser.add_argument("--certificate_batches", type=int, default=3)
    parser.add_argument("--certificate_batch_size", type=int, default=4)
    parser.add_argument("--certificate_device", default="cpu")
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--resume", dest="resume", action="store_true")
    parser.add_argument("--no_resume", dest="resume", action="store_false")
    parser.set_defaults(resume=True)
    parser.add_argument("--evaluate_only", action="store_true")
    parser.add_argument("--allow_failed_certificate", action="store_true")
    return parser


def _validate_args(args):
    positive_names = (
        "epochs",
        "batch_size",
        "hidden",
        "layers",
        "lr_step",
        "profile_batches",
        "profile_repeats",
        "certificate_batches",
        "certificate_batch_size",
    )
    for name in positive_names:
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name} must be positive")
    if args.profile_warmup_batches < 0:
        raise ValueError("--profile_warmup_batches must be non-negative")
    if args.num_workers < 0:
        raise ValueError("--num_workers must be non-negative")
    if args.tolerance <= 0:
        raise ValueError("--tolerance must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    if args.certificate_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA certificate device was requested but CUDA is unavailable"
        )


def _resolve_variable_policy(args):
    if args.variable_policy != "auto":
        resolved = args.variable_policy
    else:
        resolved = (
            "shared_var_embedding"
            if args.protocol == "atwgnns_mptp"
            else "legacy_index0"
        )
    if args.protocol == "atwgnns_mptp" and resolved != "shared_var_embedding":
        raise RuntimeError(
            "atwgnns_mptp requires shared_var_embedding for protocol alignment"
        )
    return resolved


def _training_contract(args, audit, variable_policy):
    contract = {
        "schema_version": SCHEMA_VERSION,
        "protocol": args.protocol,
        "data_sha256": audit["sha256"],
        "variable_policy": variable_policy,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "hidden": args.hidden,
        "layers": args.layers,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "lr_step": args.lr_step,
        "lr_gamma": args.lr_gamma,
        "dropout": args.dropout,
        "type_dim": args.type_dim,
        "n_rules": args.n_rules,
        "semantic_operator": "hybrid_strict_residual_plus_exact_similarity_mean_v1",
    }
    encoded = json.dumps(contract, sort_keys=True).encode("utf-8")
    return contract, hashlib.sha256(encoded).hexdigest()


def _build_model(args, vocab):
    return JoinTensorPremiseSelectionModel(
        vocab=vocab,
        hidden=args.hidden,
        layers=args.layers,
        n_edge_types=7,
        n_rules=args.n_rules,
        dropout=args.dropout,
        type_dim=args.type_dim,
        backend="exact_join",
    )


def _make_loader(
    dataset,
    *,
    batch_size,
    shuffle,
    num_workers,
    seed=None,
):
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        follow_batch=["x_s", "x_t"],
        num_workers=num_workers,
        generator=generator,
    )


def _run_loader(
    loader,
    model,
    device,
    *,
    backend,
    optimizer=None,
    collect_predictions=False,
):
    training = optimizer is not None
    model.train(training)
    model.set_backend(backend)
    total_loss = 0.0
    total_correct = 0
    total = 0
    labels = []
    logits = []
    representations = []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            batch = batch.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss = model(batch, backend=backend)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            count = int(batch.y.numel())
            total_loss += float(loss.item()) * count
            total_correct += model.corrects
            total += count
            if collect_predictions:
                labels.append(batch.y.detach().cpu())
                logits.append(model.last_logits.detach().cpu())
                representations.append(model.last_representation.detach().cpu())
    result = {
        "loss": total_loss / max(1, total),
        "acc": total_correct / max(1, total),
        "n": total,
    }
    if collect_predictions:
        result["labels"] = torch.cat(labels, dim=0)
        result["logits"] = torch.cat(logits, dim=0)
        result["representations"] = torch.cat(representations, dim=0)
    return result


def _rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def _train(
    args,
    model,
    train_dataset,
    valid_dataset,
    device,
    output_dir,
    contract,
    contract_sha256,
):
    output_dir = Path(output_dir)
    best_path = output_dir / "best_validation_acc.pt"
    last_path = output_dir / "last_training_state.pt"
    history_path = output_dir / "training_history.json"
    log_path = output_dir / "train.log"

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=args.lr_step, gamma=args.lr_gamma
    )
    history = {"train": [], "valid": []}
    start_epoch = 0
    best_val = -1.0
    best_epoch = -1
    warm_start = None

    if args.resume and last_path.exists():
        state = _load_torch(last_path, map_location=device)
        if state.get("contract_sha256") != contract_sha256:
            raise RuntimeError(
                "resume checkpoint contract differs from current arguments; "
                "use a new OUTPUT_DIR or pass --no_resume"
            )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history = state["history"]
        start_epoch = int(state["next_epoch"])
        best_val = float(state["best_val"])
        best_epoch = int(state["best_epoch"])
        _restore_rng_state(state["rng_state"])
        print(
            f"[resume] next_epoch={start_epoch} best_val={best_val:.4f} "
            f"best_epoch={best_epoch}",
            flush=True,
        )
    elif args.legacy_checkpoint:
        warm_start = load_compatible_legacy_checkpoint(
            model, args.legacy_checkpoint
        )
        print(
            f"[warm-start] loaded {warm_start['loaded_tensors']} compatible "
            "legacy tensors; new Join-Tensor layers remain newly initialized",
            flush=True,
        )

    if args.evaluate_only:
        if not best_path.exists():
            raise FileNotFoundError(
                f"--evaluate_only requires {best_path}"
            )
        checkpoint = _load_torch(best_path, map_location=device)
        model.load_state_dict(checkpoint["model"])
        return {
            "best_val": float(checkpoint["best_val"]),
            "best_epoch": int(checkpoint["best_epoch"]),
            "history": checkpoint["history"],
            "checkpoint": str(best_path),
            "warm_start": checkpoint.get("warm_start"),
            "resumed_from_epoch": start_epoch,
        }

    valid_loader = _make_loader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    if start_epoch == 0:
        log_path.write_text("", encoding="utf-8")

    for epoch in range(start_epoch, args.epochs):
        started = time.perf_counter()
        train_loader = _make_loader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            seed=args.seed + epoch,
        )
        train_result = _run_loader(
            train_loader,
            model,
            device,
            backend="exact_join",
            optimizer=optimizer,
        )
        valid_result = _run_loader(
            valid_loader,
            model,
            device,
            backend="exact_join",
        )
        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        elapsed = time.perf_counter() - started
        train_result["seconds"] = elapsed
        train_result["lr"] = current_lr
        history["train"].append(train_result)
        history["valid"].append(valid_result)
        message = (
            f"[ep {epoch:03d}] tr loss {train_result['loss']:.4f} "
            f"acc {train_result['acc']:.4f} | val loss "
            f"{valid_result['loss']:.4f} acc {valid_result['acc']:.4f} | "
            f"lr {current_lr:.3e} | {elapsed:.1f}s"
        )
        print(message, flush=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(message + "\n")

        if valid_result["acc"] > best_val:
            best_val = valid_result["acc"]
            best_epoch = epoch
            _atomic_torch_save(
                {
                    "model": {
                        name: value.detach().cpu().clone()
                        for name, value in model.state_dict().items()
                    },
                    "best_val": best_val,
                    "best_epoch": best_epoch,
                    "history": history,
                    "contract": contract,
                    "contract_sha256": contract_sha256,
                    "warm_start": warm_start,
                },
                best_path,
            )

        _atomic_torch_save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "history": history,
                "next_epoch": epoch + 1,
                "best_val": best_val,
                "best_epoch": best_epoch,
                "contract": contract,
                "contract_sha256": contract_sha256,
                "rng_state": _rng_state(),
            },
            last_path,
        )
        save_json(history, history_path)

    if not best_path.exists():
        raise RuntimeError("training completed without a validation checkpoint")
    checkpoint = _load_torch(best_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    return {
        "best_val": float(checkpoint["best_val"]),
        "best_epoch": int(checkpoint["best_epoch"]),
        "history": checkpoint["history"],
        "checkpoint": str(best_path),
        "warm_start": checkpoint.get("warm_start"),
        "resumed_from_epoch": start_epoch,
    }


def _evaluate_backend(args, model, dataset, device, backend):
    loader = _make_loader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    raw = _run_loader(
        loader,
        model,
        device,
        backend=backend,
        collect_predictions=True,
    )
    probabilities = torch.softmax(raw["logits"], dim=1)[:, 1]
    predictions = raw["logits"].argmax(dim=1)
    metrics = binary_metrics(
        raw["labels"].numpy(), predictions.numpy(), probabilities.numpy()
    )
    metrics["loss"] = raw["loss"]
    return {
        "labels": raw["labels"],
        "logits": raw["logits"],
        "representations": raw["representations"],
        "predictions": predictions,
        "positive_scores": probabilities,
        "metrics": metrics,
    }


def _gradient_certificate(
    args,
    state_dict,
    vocab,
    explicit_dataset,
    exact_dataset,
):
    device = torch.device(args.certificate_device)
    model = _build_model(args, vocab).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    explicit_loader = _make_loader(
        explicit_dataset,
        batch_size=args.certificate_batch_size,
        shuffle=False,
        num_workers=0,
    )
    exact_loader = _make_loader(
        exact_dataset,
        batch_size=args.certificate_batch_size,
        shuffle=False,
        num_workers=0,
    )
    max_forward = 0.0
    max_representation = 0.0
    max_loss = 0.0
    max_gradient = 0.0
    max_gradient_parameter = ""
    checked_batches = 0
    details = []

    for batch_index, (explicit_batch, exact_batch) in enumerate(
        zip(explicit_loader, exact_loader)
    ):
        if batch_index >= args.certificate_batches:
            break
        explicit_batch = explicit_batch.to(device)
        exact_batch = exact_batch.to(device)
        if not torch.equal(explicit_batch.y, exact_batch.y):
            raise RuntimeError("certificate loaders produced different labels")

        model.zero_grad(set_to_none=True)
        explicit_loss = model(explicit_batch, backend="explicit")
        explicit_logits = model.last_logits.detach().clone()
        explicit_representation = model.last_representation.detach().clone()
        explicit_loss.backward()
        explicit_gradients = {
            name: (
                None if parameter.grad is None else parameter.grad.detach().clone()
            )
            for name, parameter in model.named_parameters()
        }

        model.zero_grad(set_to_none=True)
        exact_loss = model(exact_batch, backend="exact_join")
        exact_logits = model.last_logits.detach().clone()
        exact_representation = model.last_representation.detach().clone()
        exact_loss.backward()

        forward_error = float(
            (explicit_logits - exact_logits).abs().max().item()
        )
        representation_error = float(
            (explicit_representation - exact_representation)
            .abs()
            .max()
            .item()
        )
        loss_error = abs(float(explicit_loss.item()) - float(exact_loss.item()))
        batch_gradient = 0.0
        batch_parameter = ""
        none_mismatches = []
        for name, parameter in model.named_parameters():
            left = explicit_gradients[name]
            right = parameter.grad
            if left is None or right is None:
                if (left is None) != (right is None):
                    none_mismatches.append(name)
                continue
            error = float((left - right).abs().max().item())
            if error > batch_gradient:
                batch_gradient = error
                batch_parameter = name
        if none_mismatches:
            raise RuntimeError(
                "gradient presence differs between backends: "
                + ", ".join(none_mismatches[:5])
            )
        max_forward = max(max_forward, forward_error)
        max_representation = max(max_representation, representation_error)
        max_loss = max(max_loss, loss_error)
        if batch_gradient > max_gradient:
            max_gradient = batch_gradient
            max_gradient_parameter = batch_parameter
        details.append(
            {
                "batch": batch_index,
                "examples": int(explicit_batch.y.numel()),
                "max_forward_abs_error": forward_error,
                "max_graph_representation_abs_error": representation_error,
                "loss_abs_error": loss_error,
                "max_gradient_abs_error": batch_gradient,
                "max_gradient_parameter": batch_parameter,
            }
        )
        checked_batches += 1

    if checked_batches == 0:
        raise RuntimeError("gradient certificate did not receive any batches")
    model.zero_grad(set_to_none=True)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "device": str(device),
        "batches": checked_batches,
        "batch_size": args.certificate_batch_size,
        "max_forward_abs_error": max_forward,
        "max_graph_representation_abs_error": max_representation,
        "max_loss_abs_error": max_loss,
        "max_gradient_abs_error": max_gradient,
        "max_gradient_parameter": max_gradient_parameter,
        "per_batch": details,
    }


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _profile_once(args, model, dataset, device, backend):
    loader = _make_loader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    model.eval()
    for batch_index, batch in enumerate(loader):
        if batch_index >= args.profile_warmup_batches:
            break
        batch = batch.to(device)
        with torch.no_grad():
            model(batch, backend=backend)
        _synchronize(device)

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    inference_seconds = 0.0
    inference_examples = 0
    inference_batches = 0
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if batch_index >= args.profile_batches:
                break
            batch = batch.to(device)
            _synchronize(device)
            started = time.perf_counter()
            model(batch, backend=backend)
            _synchronize(device)
            inference_seconds += time.perf_counter() - started
            inference_examples += int(batch.y.numel())
            inference_batches += 1
    peak_inference = (
        int(torch.cuda.max_memory_allocated(device))
        if device.type == "cuda"
        else None
    )

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    backward_seconds = 0.0
    backward_examples = 0
    backward_batches = 0
    for batch_index, batch in enumerate(loader):
        if batch_index >= args.profile_batches:
            break
        batch = batch.to(device)
        model.zero_grad(set_to_none=True)
        _synchronize(device)
        started = time.perf_counter()
        loss = model(batch, backend=backend)
        loss.backward()
        _synchronize(device)
        backward_seconds += time.perf_counter() - started
        backward_examples += int(batch.y.numel())
        backward_batches += 1
    peak_backward = (
        int(torch.cuda.max_memory_allocated(device))
        if device.type == "cuda"
        else None
    )
    model.zero_grad(set_to_none=True)

    if inference_batches == 0 or backward_batches == 0:
        raise RuntimeError("profiling did not receive any batches")
    return {
        "inference_ms_per_batch": (
            1000.0 * inference_seconds / inference_batches
        ),
        "inference_examples_per_second": (
            inference_examples / max(inference_seconds, 1e-12)
        ),
        "forward_backward_ms_per_batch": (
            1000.0 * backward_seconds / backward_batches
        ),
        "forward_backward_examples_per_second": (
            backward_examples / max(backward_seconds, 1e-12)
        ),
        "profiled_inference_batches": inference_batches,
        "profiled_backward_batches": backward_batches,
        "peak_gpu_memory_bytes": (
            max(peak_inference, peak_backward)
            if peak_inference is not None and peak_backward is not None
            else None
        ),
        "peak_inference_gpu_memory_bytes": peak_inference,
        "peak_backward_gpu_memory_bytes": peak_backward,
    }


def _median_profile(repeats):
    keys = (
        "inference_ms_per_batch",
        "inference_examples_per_second",
        "forward_backward_ms_per_batch",
        "forward_backward_examples_per_second",
    )
    result = {
        key: float(statistics.median(item[key] for item in repeats))
        for key in keys
    }
    result["profiled_inference_batches"] = repeats[0][
        "profiled_inference_batches"
    ]
    result["profiled_backward_batches"] = repeats[0][
        "profiled_backward_batches"
    ]
    memory_values = [
        item["peak_gpu_memory_bytes"]
        for item in repeats
        if item["peak_gpu_memory_bytes"] is not None
    ]
    result["peak_gpu_memory_bytes"] = (
        int(statistics.median(memory_values)) if memory_values else None
    )
    result["repeats"] = repeats
    return result


def _profile_backends(
    args,
    model,
    explicit_dataset,
    exact_dataset,
    device,
    explicit_payload_bytes,
    exact_payload_bytes,
):
    collected = {"explicit": [], "exact_join": []}
    datasets = {
        "explicit": explicit_dataset,
        "exact_join": exact_dataset,
    }
    for repeat in range(args.profile_repeats):
        order = (
            ("explicit", "exact_join")
            if repeat % 2 == 0
            else ("exact_join", "explicit")
        )
        for backend in order:
            print(
                f"[profile] repeat={repeat + 1}/{args.profile_repeats} "
                f"backend={backend}",
                flush=True,
            )
            collected[backend].append(
                _profile_once(
                    args, model, datasets[backend], device, backend
                )
            )
    explicit = _median_profile(collected["explicit"])
    exact = _median_profile(collected["exact_join"])
    explicit["relation_payload_bytes"] = int(explicit_payload_bytes)
    exact["relation_payload_bytes"] = int(exact_payload_bytes)
    return {
        "scope": "model_compute_only_excludes_dataloader_and_host_to_device",
        "split": "test",
        "batch_size": args.batch_size,
        "warmup_batches": args.profile_warmup_batches,
        "requested_profile_batches": args.profile_batches,
        "profile_repeats": args.profile_repeats,
        "backends": {"explicit": explicit, "exact_join": exact},
        "payload_reduction_fraction": 1.0
        - (exact_payload_bytes / max(1, explicit_payload_bytes)),
        "payload_compression_ratio": explicit_payload_bytes
        / max(1, exact_payload_bytes),
        "inference_speedup": explicit["inference_ms_per_batch"]
        / max(1e-12, exact["inference_ms_per_batch"]),
        "forward_backward_speedup": explicit[
            "forward_backward_ms_per_batch"
        ]
        / max(1e-12, exact["forward_backward_ms_per_batch"]),
    }


def _jsonable_backend(result):
    return {
        "metrics": result["metrics"],
        "examples": int(result["labels"].numel()),
    }


def _enrich_compression_totals(totals):
    result = {
        key: value for key, value in totals.items() if key != "relations"
    }
    result["relation_names"] = {
        REL_NAMES[int(relation)]: values
        for relation, values in totals["relations"].items()
    }
    return result


def main():
    args = _build_parser().parse_args()
    _validate_args(args)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir).resolve()

    project_root = Path(__file__).resolve().parent.parent
    package_dir = project_root / "lpwl_v72"
    frozen_hashes = verify_frozen_method(str(project_root), str(package_dir))
    audit = audit_data(
        args.data_root,
        profile=args.protocol,
        provenance_manifest=args.provenance_manifest,
    )
    save_json(audit, output_dir / "protocol_manifest.json")
    if not args.allow_protocol_mismatch:
        enforce_audit(
            audit,
            require_atwgnns_provenance=args.require_atwgnns_provenance,
        )
    variable_policy = _resolve_variable_policy(args)
    contract, contract_sha256 = _training_contract(
        args, audit, variable_policy
    )
    save_json(
        {"contract": contract, "sha256": contract_sha256},
        output_dir / "training_contract.json",
    )

    set_seed(args.seed)
    statements = Statements(osp.join(args.data_root, "statements"))
    node_dict = load_pickle(osp.join(args.data_root, "node_dict.pkl"))
    print(
        f"[protocol] profile={args.protocol} "
        f"structural_match={audit['structural_match']} "
        f"strict_atwgnns={audit['strict_atwgnns_comparable']}",
        flush=True,
    )
    print(
        f"[data] statements={len(statements)} vocab={len(node_dict)} "
        f"cache={audit['cache_tag']}",
        flush=True,
    )

    base_datasets = {}
    compression_payloads = {}
    compression_paths = {}
    source_id = hashlib.sha256(
        (
            "|".join(audit["sha256"].values())
            + "|"
            + variable_policy
        ).encode("utf-8")
    ).hexdigest()
    for split in ("train", "valid", "test"):
        base = FormulaGraphDataset(
            osp.join(args.data_root, split),
            split_name=split,
            statements=statements,
            node_dict=node_dict,
            rename=False,
            cache_tag=audit["cache_tag"] + "_" + variable_policy,
            strict_parse=not args.allow_parse_skips,
            variable_policy=variable_policy,
        )
        expected_count = audit["split_stats"][split]["count"]
        if len(base) != expected_count and not args.allow_parse_skips:
            raise RuntimeError(
                f"{split}: processed {len(base)} != raw {expected_count}"
            )
        payload, cache_path = build_or_load_compression_cache(
            base,
            split=split,
            cache_dir=cache_dir,
            source_id=source_id,
        )
        base_datasets[split] = base
        compression_payloads[split] = payload
        compression_paths[split] = cache_path
        print(
            f"[data] {split}={len(base)} similarity_edges="
            f"{payload['totals']['similarity_edges']} slots="
            f"{payload['totals']['slots']} memberships="
            f"{payload['totals']['memberships']}",
            flush=True,
        )

    exact_datasets = {
        split: TensorizedDataset(
            base_datasets[split],
            compression_payloads[split]["records"],
            "exact_join",
        )
        for split in base_datasets
    }
    explicit_test_dataset = TensorizedDataset(
        base_datasets["test"],
        compression_payloads["test"]["records"],
        "explicit",
    )

    device = torch.device(args.device)
    model = _build_model(args, len(node_dict)).to(device)
    num_parameters = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"[model] Join-Tensor hybrid params={num_parameters / 1e6:.2f}M "
        f"hidden={args.hidden} layers={args.layers}",
        flush=True,
    )
    print(
        "[model] strict witnesses=explicit nonlinear residual; "
        "similarity relations=exact relation-wise Join-Tensor mean",
        flush=True,
    )
    print(
        "[evaluation] validation-ACC checkpoint selection; semantic test model "
        "evaluated once and replayed through two equivalent backends",
        flush=True,
    )
    training = _train(
        args,
        model,
        exact_datasets["train"],
        exact_datasets["valid"],
        device,
        output_dir,
        contract,
        contract_sha256,
    )

    checkpoint_payload = _load_torch(training["checkpoint"], map_location="cpu")
    checkpoint_state = checkpoint_payload["model"]
    model.load_state_dict(checkpoint_state)
    model.to(device)
    exact_test = _evaluate_backend(
        args, model, exact_datasets["test"], device, "exact_join"
    )
    explicit_test = _evaluate_backend(
        args, model, explicit_test_dataset, device, "explicit"
    )
    if not torch.equal(exact_test["labels"], explicit_test["labels"]):
        raise RuntimeError("explicit and exact test labels differ")

    logit_difference = (
        explicit_test["logits"] - exact_test["logits"]
    ).abs()
    score_difference = (
        explicit_test["positive_scores"] - exact_test["positive_scores"]
    ).abs()
    representation_difference = (
        explicit_test["representations"] - exact_test["representations"]
    ).abs()
    disagreements = int(
        (explicit_test["predictions"] != exact_test["predictions"])
        .sum()
        .item()
    )
    certificate = _gradient_certificate(
        args,
        checkpoint_state,
        len(node_dict),
        explicit_test_dataset,
        exact_datasets["test"],
    )
    exactness = {
        "reference_backend": "explicit",
        "candidate_backend": "exact_join",
        "same_checkpoint": True,
        "tolerance": args.tolerance,
        "prediction_disagreements": disagreements,
        "max_test_logit_abs_error": float(logit_difference.max().item()),
        "mean_test_logit_abs_error": float(logit_difference.mean().item()),
        "max_test_graph_representation_abs_error": float(
            representation_difference.max().item()
        ),
        "mean_test_graph_representation_abs_error": float(
            representation_difference.mean().item()
        ),
        "max_test_positive_score_abs_error": float(score_difference.max().item()),
        "metric_abs_differences": {
            name: abs(
                float(explicit_test["metrics"][name])
                - float(exact_test["metrics"][name])
            )
            for name in ("acc", "f1", "auroc", "auprc")
        },
        "deterministic_certificate": certificate,
    }

    test_totals = compression_payloads["test"]["totals"]
    efficiency = _profile_backends(
        args,
        model,
        explicit_test_dataset,
        exact_datasets["test"],
        device,
        test_totals["explicit_bytes"],
        test_totals["exact_join_bytes"],
    )
    checks = {
        "protocol_audit_passed": bool(
            audit["structural_match"] or args.allow_protocol_mismatch
        ),
        "compression_reconstruction_audited": True,
        "same_checkpoint_for_both_backends": True,
        "zero_prediction_disagreements": disagreements == 0,
        "deterministic_forward_within_tolerance": certificate[
            "max_forward_abs_error"
        ]
        <= args.tolerance,
        "deterministic_gradient_within_tolerance": certificate[
            "max_gradient_abs_error"
        ]
        <= args.tolerance,
        "full_test_logits_within_tolerance": exactness[
            "max_test_logit_abs_error"
        ]
        <= args.tolerance,
        "full_test_graph_representation_within_tolerance": exactness[
            "max_test_graph_representation_abs_error"
        ]
        <= args.tolerance,
    }
    publication_readiness = {
        "passed": all(checks.values()),
        "checks": checks,
        "single_seed_limitation": (
            "Seed 42 only. This is sufficient for a deterministic backend "
            "equivalence certificate, but not for a stochastic superiority "
            "claim about task accuracy."
        ),
    }

    compression = {
        "cache_version": compression_payloads["test"]["identity"]["version"],
        "cache_paths": compression_paths,
        "splits": {
            split: _enrich_compression_totals(payload["totals"])
            for split, payload in compression_payloads.items()
        },
    }
    total_explicit = sum(
        payload["totals"]["explicit_bytes"]
        for payload in compression_payloads.values()
    )
    total_exact = sum(
        payload["totals"]["exact_join_bytes"]
        for payload in compression_payloads.values()
    )
    compression["all_splits"] = {
        "explicit_bytes": total_explicit,
        "exact_join_bytes": total_exact,
        "storage_compression_ratio": total_explicit / max(1, total_exact),
        "payload_reduction_fraction": 1.0
        - total_exact / max(1, total_explicit),
    }

    predictions_path = output_dir / "test_predictions_both_backends.json"
    save_json(
        {
            "test_split_sha256": audit["sha256"]["test"],
            "sample_index": list(range(int(exact_test["labels"].numel()))),
            "y_true": exact_test["labels"].tolist(),
            "explicit": {
                "y_pred": explicit_test["predictions"].tolist(),
                "positive_score": explicit_test["positive_scores"].tolist(),
                "logits": explicit_test["logits"].tolist(),
            },
            "exact_join": {
                "y_pred": exact_test["predictions"].tolist(),
                "positive_score": exact_test["positive_scores"].tolist(),
                "logits": exact_test["logits"].tolist(),
            },
        },
        predictions_path,
    )

    result = {
        "schema_version": SCHEMA_VERSION,
        "experiment": {
            "name": "MPTP2078 Exact Join-Tensor execution ablation",
            "seed": args.seed,
            "selection_metric": "validation_accuracy",
            "test_semantic_evaluations": 1,
            "backend_replays": 2,
            "comparison_type": "paired_same_checkpoint_backend_equivalence",
        },
        "method_contract": {
            "input": "original MPTP first-order formula graphs",
            "clause_level_lifting": False,
            "strict_relations": ["unifiable", "complementary_literal"],
            "strict_relation_execution": "explicit nonlinear residual edges",
            "similarity_relations": [
                REL_NAMES[relation] for relation in SIMILARITY_RELATIONS
            ],
            "similarity_operator": (
                "relation-wise weighted mean with shared linear transform"
            ),
            "explicit_backend": "materialized similarity edges",
            "exact_join_backend": (
                "lossless biclique slots and sparse membership contractions"
            ),
            "cross_attention": "full cross-formula attention after alignment",
            "literal_witness_pool": "strict proof-witness edges",
            "historical_checkpoint_relabeling_allowed": False,
        },
        "protocol": audit,
        "training_contract": contract,
        "training_contract_sha256": contract_sha256,
        "training": training,
        "test_backends": {
            "explicit": _jsonable_backend(explicit_test),
            "exact_join": _jsonable_backend(exact_test),
        },
        "exactness": exactness,
        "efficiency": efficiency,
        "compression": compression,
        "publication_readiness": publication_readiness,
        "artifacts": {
            "checkpoint": training["checkpoint"],
            "predictions": str(predictions_path),
        },
        "source_integrity": {
            "frozen_lpwl_v72_sha256": frozen_hashes,
            "lpwl_v72_source_sha256": source_hashes(str(package_dir)),
            "join_tensor_source_sha256": {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(
                    (project_root / "join_tensor_ablation").glob("*.py")
                )
            },
        },
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "device": str(device),
            "gpu_name": (
                torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else None
            ),
            "command": [
                sys.executable,
                "-m",
                "join_tensor_ablation.experiment",
                *sys.argv[1:],
            ],
        },
    }
    report_paths = write_reports(result, output_dir)
    print(
        f"[done] exact_join test_acc={exact_test['metrics']['acc']:.4f} "
        f"f1={exact_test['metrics']['f1']:.4f} "
        f"disagreements={disagreements} "
        f"max_logit_error={exactness['max_test_logit_abs_error']:.3e} "
        f"max_grad_error={certificate['max_gradient_abs_error']:.3e}",
        flush=True,
    )
    print(
        f"[done] payload_reduction="
        f"{100.0 * efficiency['payload_reduction_fraction']:.2f}% "
        f"inference_speedup={efficiency['inference_speedup']:.3f}x "
        f"certificate={'PASS' if publication_readiness['passed'] else 'FAIL'}",
        flush=True,
    )
    for name, path in report_paths.items():
        print(f"[artifact] {name}={path}", flush=True)
    if not publication_readiness["passed"] and not args.allow_failed_certificate:
        raise SystemExit(
            "Exactness certificate failed. Artifacts were written; do not use "
            "the table as a lossless-result claim."
        )


if __name__ == "__main__":
    main()
