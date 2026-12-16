import torch
import torch.nn as nn

from lpwl_v72.model import (
    CrossAttention,
    DAGEmbeddingTyped,
    Initialization,
    LearnableRuleWeight,
    LiteralWitnessPool,
    NodeSymbolRule,
)
from lpwl_v72.unification_feature import REL_NAMES

from .operators import HybridProofWitnessAlignment


class JoinTensorPremiseSelectionModel(nn.Module):
    def __init__(
        self,
        vocab,
        hidden,
        layers,
        n_edge_types=7,
        n_rules=8,
        dropout=0.1,
        type_dim=16,
        backend="exact_join",
    ):
        super().__init__()
        self.backend = backend
        self.init = Initialization(vocab, hidden)
        self.node_rule = NodeSymbolRule(vocab, hidden)
        self.emb = DAGEmbeddingTyped(
            hidden,
            layers,
            n_edge_types=n_edge_types,
            type_dim=type_dim,
            dropout=dropout,
        )
        self.align = HybridProofWitnessAlignment(
            hidden, len(REL_NAMES), rel_dim=type_dim, dropout=dropout
        )
        self.cross_attn = CrossAttention(hidden, dropout=dropout)
        self.witness = LiteralWitnessPool(
            hidden, len(REL_NAMES), rel_dim=type_dim, dropout=dropout
        )
        self.rule_w = LearnableRuleWeight(
            hidden, K=n_rules, dropout=dropout
        )
        self.cls = nn.Sequential(
            nn.Linear(hidden * 6, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2),
        )
        self.crit = nn.CrossEntropyLoss()
        self.last_logits = None
        self.last_representation = None
        self.corrects = 0

    def set_backend(self, backend):
        if backend not in {"explicit", "exact_join"}:
            raise ValueError(backend)
        self.backend = backend

    def _encode(self, x, twi, rt_tm, rt_mb):
        hidden = self.init(x)
        hidden = self.node_rule(x, hidden)
        return self.emb(hidden, twi, rt_tm, rt_mb)

    def forward(self, batch, backend=None):
        backend = backend or self.backend
        h_s = self._encode(
            batch.x_s,
            batch.term_walk_index_s,
            batch.rt_tm_s,
            batch.rt_mb_s,
        )
        h_t = self._encode(
            batch.x_t,
            batch.term_walk_index_t,
            batch.rt_tm_t,
            batch.rt_mb_t,
        )
        h_s, h_t = self.align(h_s, h_t, batch, backend)
        g_s, g_t = self.cross_attn(
            h_s, batch.x_s_batch, h_t, batch.x_t_batch
        )
        witness_s, witness_t = self.witness(
            h_s,
            h_t,
            batch.strict_edge_index,
            batch.strict_edge_type,
            batch.strict_edge_weight,
            batch.literal_mask_s,
            batch.literal_mask_t,
            batch.x_s_batch,
            batch.x_t_batch,
        )
        g_s = self.rule_w(g_s)
        g_t = self.rule_w(g_t)
        representation = torch.cat(
            [
                g_s,
                g_t,
                witness_s,
                witness_t,
                g_s * g_t,
                (g_s - g_t).abs(),
            ],
            dim=-1,
        )
        self.last_representation = representation
        logits = self.cls(representation)
        self.last_logits = logits
        prediction = logits.argmax(dim=1)
        self.corrects = int((prediction == batch.y).sum().item())
        return self.crit(logits, batch.y)


def load_compatible_legacy_checkpoint(model, checkpoint_path):
    payload = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(payload, dict) and "model" in payload:
        payload = payload["model"]
    if not isinstance(payload, dict):
        raise TypeError("legacy checkpoint is not a state dictionary")
    current = model.state_dict()
    compatible = {}
    for name, value in payload.items():
        candidates = [name]
        if name.startswith("align."):
            candidates.insert(0, "align.strict." + name[len("align."):])
        for candidate in candidates:
            if candidate in current and current[candidate].shape == value.shape:
                compatible[candidate] = value
                break
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    return {
        "source": str(checkpoint_path),
        "loaded_tensors": len(compatible),
        "missing_tensors": list(missing),
        "unexpected_tensors": list(unexpected),
    }
