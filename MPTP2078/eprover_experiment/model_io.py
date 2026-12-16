import json
import re
from pathlib import Path

import torch

from lpwl_v72.model import PremiseSelectionModel

from .common import sha256_file


def _torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_state_dict(path):
    payload = _torch_load(path)
    if isinstance(payload, dict):
        for key in ("model", "state_dict", "model_state_dict"):
            candidate = payload.get(key)
            if isinstance(candidate, dict):
                payload = candidate
                break
    if not isinstance(payload, dict) or not payload:
        raise RuntimeError(f"checkpoint is not a non-empty state_dict: {path}")
    if all(key.startswith("module.") for key in payload):
        payload = {key[len("module."):]: value for key, value in payload.items()}
    return payload


def infer_model_config(state_dict, node_dict_size):
    embedding = state_dict.get("init.embedding.weight")
    if embedding is None or embedding.ndim != 2:
        raise RuntimeError("checkpoint lacks init.embedding.weight")
    vocab, hidden = (int(value) for value in embedding.shape)
    if vocab != int(node_dict_size):
        raise RuntimeError(
            f"node_dict/checkpoint vocabulary mismatch: {node_dict_size} != {vocab}"
        )

    layer_ids = {
        int(match.group(1))
        for key in state_dict
        for match in [re.match(r"emb\.F_T\.(\d+)\.lin\.weight$", key)]
        if match
    }
    if not layer_ids or layer_ids != set(range(max(layer_ids) + 1)):
        raise RuntimeError("cannot infer a contiguous GNN layer count from checkpoint")

    rules = state_dict.get("rule_w.rules")
    relation_embedding = state_dict.get("align.rel_emb.weight")
    if rules is None or relation_embedding is None:
        raise RuntimeError("checkpoint lacks LPWL rule or relation parameters")
    return {
        "vocab": vocab,
        "hidden": hidden,
        "layers": len(layer_ids),
        "n_rules": int(rules.shape[0]),
        "type_dim": int(relation_embedding.shape[1]),
    }


def _adjacent_summary(checkpoint):
    checkpoint = Path(checkpoint)
    candidates = [checkpoint.parent / "summary.json"]
    candidates.extend(checkpoint.parent.glob("*_summary.json"))
    for path in candidates:
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8")), path
            except (json.JSONDecodeError, OSError):
                continue
    return {}, None


def resolve_model_spec(checkpoint, node_dict_size, variable_policy="auto", dropout=None):
    state_dict = load_state_dict(checkpoint)
    config = infer_model_config(state_dict, node_dict_size)
    summary, summary_path = _adjacent_summary(checkpoint)
    summary_args = summary.get("args", {}) if isinstance(summary, dict) else {}

    if dropout is None:
        dropout = float(summary_args.get("dropout", 0.1))
    if variable_policy == "auto":
        variable_policy = summary.get("resolved_variable_policy", "legacy_index0")
    if variable_policy not in {"legacy_index0", "shared_var_embedding"}:
        raise RuntimeError(f"unsupported variable policy: {variable_policy}")

    config.update({"dropout": float(dropout), "variable_policy": variable_policy})
    return {
        "state_dict": state_dict,
        "config": config,
        "checkpoint": str(Path(checkpoint).resolve()),
        "checkpoint_sha256": sha256_file(checkpoint),
        "summary": summary,
        "summary_path": str(summary_path.resolve()) if summary_path else None,
    }


def build_model(spec, device):
    config = spec["config"]
    model = PremiseSelectionModel(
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
    )
    model.load_state_dict(spec["state_dict"], strict=True)
    return model.to(device)


def select_validation_checkpoint(results_root):
    results_root = Path(results_root)
    candidates = []
    for summary_path in sorted(results_root.glob("seed_*/summary.json")):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        checkpoint = summary_path.parent / "best_validation_acc.pt"
        if not checkpoint.is_file():
            continue
        validation_acc = summary.get("best_validation_acc")
        if validation_acc is None:
            continue
        seed = summary.get("args", {}).get("seed", summary_path.parent.name)
        candidates.append((float(validation_acc), str(seed), checkpoint, summary_path))
    if not candidates:
        raise RuntimeError(
            f"no validation-selected seed checkpoint found under {results_root}"
        )
    candidates.sort(key=lambda item: (-item[0], item[1]))
    validation_acc, seed, checkpoint, summary_path = candidates[0]
    return {
        "checkpoint": str(checkpoint.resolve()),
        "selection": "maximum binary validation accuracy across completed seeds",
        "validation_acc": validation_acc,
        "seed": seed,
        "summary_path": str(summary_path.resolve()),
        "candidate_count": len(candidates),
    }

