import math
import random
from collections import defaultdict


def binary_confusion(y_true, y_pred):
    tp = sum(1 for y, p in zip(y_true, y_pred) if y == 1 and p == 1)
    tn = sum(1 for y, p in zip(y_true, y_pred) if y == 0 and p == 0)
    fp = sum(1 for y, p in zip(y_true, y_pred) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(y_true, y_pred) if y == 1 and p == 0)
    return tp, tn, fp, fn


def auc_roc(y_true, scores):
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    pairs = sorted(zip(scores, y_true), key=lambda x: x[0])
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j + 1
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def average_precision(y_true, scores):
    n_pos = sum(y_true)
    if n_pos == 0:
        return None
    ranked = sorted(zip(scores, y_true), key=lambda x: x[0], reverse=True)
    hits = 0
    total = 0.0
    for idx, (_, label) in enumerate(ranked, start=1):
        if label == 1:
            hits += 1
            total += hits / idx
    return total / n_pos


def binary_metrics(y_true, y_pred, scores=None):
    tp, tn, fp, fn = binary_confusion(y_true, y_pred)
    total = max(1, tp + tn + fp + fn)
    acc = (tp + tn) / total
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    specificity = tn / max(1, tn + fp)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    balanced_acc = 0.5 * (recall + specificity)
    denom = math.sqrt(max(1e-12, (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = ((tp * tn) - (fp * fn)) / denom
    out = {
        "acc": acc,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "balanced_acc": balanced_acc,
        "mcc": mcc,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }
    if scores is not None:
        out["auc_roc"] = auc_roc(y_true, scores)
        out["average_precision"] = average_precision(y_true, scores)
    return out


def bootstrap_ci(y_true, y_pred, scores=None, n_boot=1000, seed=42, metrics=("acc", "f1", "recall", "auc_roc", "average_precision")):
    if not y_true:
        return {}
    rng = random.Random(seed)
    n = len(y_true)
    vals = {name: [] for name in metrics}
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        yt = [y_true[i] for i in idxs]
        yp = [y_pred[i] for i in idxs]
        sc = [scores[i] for i in idxs] if scores is not None else None
        bm = binary_metrics(yt, yp, sc)
        for name in metrics:
            value = bm.get(name)
            if value is not None:
                vals[name].append(value)
    ci = {}
    for name, values in vals.items():
        if not values:
            continue
        values.sort()
        ci[name] = {
            "low": values[int(0.025 * (len(values) - 1))],
            "high": values[int(0.975 * (len(values) - 1))],
            "n_boot": len(values),
        }
    return ci


def wilson_ci(successes, total, z=1.96):
    if total <= 0:
        return {"low": 0.0, "high": 0.0}
    p = successes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denom
    return {"low": max(0.0, center - half), "high": min(1.0, center + half)}


def _dcg(labels):
    return sum((2**label - 1) / math.log2(idx + 2) for idx, label in enumerate(labels))


def ranking_metrics(y_true, scores, group_ids, ks=(1, 10, 32), include_empty=False):
    grouped = defaultdict(list)
    for y, score, gid in zip(y_true, scores, group_ids):
        grouped[int(gid)].append((float(score), int(y)))
    totals = {f"recall@{k}": 0.0 for k in ks}
    totals.update({f"precision@{k}": 0.0 for k in ks})
    totals["mrr"] = 0.0
    totals["ndcg"] = 0.0
    used_groups = 0
    for items in grouped.values():
        labels = [label for _, label in sorted(items, key=lambda x: x[0], reverse=True)]
        n_pos = sum(labels)
        if n_pos == 0:
            if include_empty:
                used_groups += 1
            continue
        used_groups += 1
        for k in ks:
            top = labels[:k]
            totals[f"recall@{k}"] += sum(top) / n_pos
            totals[f"precision@{k}"] += sum(top) / max(1, k)
        rr = 0.0
        for idx, label in enumerate(labels, start=1):
            if label:
                rr = 1.0 / idx
                break
        totals["mrr"] += rr
        ideal = sorted(labels, reverse=True)
        ideal_dcg = _dcg(ideal)
        totals["ndcg"] += _dcg(labels) / ideal_dcg if ideal_dcg > 0 else 0.0
    return {k: v / max(1, used_groups) for k, v in totals.items()} | {"groups": used_groups}


def mcnemar_exact(a_correct, b_correct):
    b01 = sum(1 for a, b in zip(a_correct, b_correct) if a and not b)
    b10 = sum(1 for a, b in zip(a_correct, b_correct) if (not a) and b)
    n = b01 + b10
    if n == 0:
        return {"b01": b01, "b10": b10, "p_value": 1.0}
    k = min(b01, b10)
    p = 2 * sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1))
    return {"b01": b01, "b10": b10, "p_value": min(1.0, p)}
