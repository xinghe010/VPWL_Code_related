import math

import numpy as np


METRIC_NAMES = (
    "acc",
    "precision",
    "recall",
    "specificity",
    "f1",
    "balanced_acc",
    "mcc",
    "auroc",
    "auprc",
)


def _as_binary_array(values, name):
    array = np.asarray(values, dtype=np.int64).reshape(-1)
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isin(array, (0, 1)).all():
        raise ValueError(f"{name} must contain only 0 and 1")
    return array


def roc_auc(y_true, scores):
    y_true = _as_binary_array(y_true, "y_true")
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if scores.size != y_true.size:
        raise ValueError("scores and y_true must have equal length")
    positives = int(y_true.sum())
    negatives = int(y_true.size - positives)
    if positives == 0 or negatives == 0:
        return float("nan")

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.size, dtype=np.float64)
    start = 0
    while start < scores.size:
        end = start + 1
        while end < scores.size and sorted_scores[end] == sorted_scores[start]:
            end += 1
        average_rank = 0.5 * ((start + 1) + end)
        ranks[order[start:end]] = average_rank
        start = end

    positive_rank_sum = float(ranks[y_true == 1].sum())
    return (
        positive_rank_sum - positives * (positives + 1) / 2.0
    ) / (positives * negatives)


def average_precision(y_true, scores):
    y_true = _as_binary_array(y_true, "y_true")
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if scores.size != y_true.size:
        raise ValueError("scores and y_true must have equal length")
    positives = int(y_true.sum())
    if positives == 0:
        return float("nan")

    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = y_true[order]
    tp = 0
    fp = 0
    previous_recall = 0.0
    area = 0.0
    start = 0
    while start < scores.size:
        end = start + 1
        while end < scores.size and sorted_scores[end] == sorted_scores[start]:
            end += 1
        group = sorted_labels[start:end]
        tp += int(group.sum())
        fp += int(group.size - group.sum())
        recall = tp / positives
        precision = tp / max(1, tp + fp)
        area += (recall - previous_recall) * precision
        previous_recall = recall
        start = end
    return area


def binary_metrics(y_true, y_pred, scores):
    y_true = _as_binary_array(y_true, "y_true")
    y_pred = _as_binary_array(y_pred, "y_pred")
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if y_pred.size != y_true.size or scores.size != y_true.size:
        raise ValueError("y_true, y_pred, and scores must have equal length")

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    total = tp + tn + fp + fn

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    specificity = tn / max(1, tn + fp)
    f1 = 2.0 * precision * recall / max(1e-15, precision + recall)
    denominator = math.sqrt(
        max(0.0, (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    )
    mcc = ((tp * tn) - (fp * fn)) / denominator if denominator else 0.0

    return {
        "acc": (tp + tn) / max(1, total),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "balanced_acc": 0.5 * (recall + specificity),
        "mcc": mcc,
        "auroc": roc_auc(y_true, scores),
        "auprc": average_precision(y_true, scores),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "n": total,
    }


T_CRITICAL_975 = {
    1: 12.706204736,
    2: 4.30265273,
    3: 3.182446305,
    4: 2.776445105,
    5: 2.570581836,
    6: 2.446911851,
    7: 2.364624252,
    8: 2.306004135,
    9: 2.262157163,
    10: 2.228138852,
    15: 2.131449546,
    20: 2.085963447,
    30: 2.042272456,
}


def mean_sd_t95(values):
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size < 2:
        raise ValueError("at least two independent runs are required")
    if not np.isfinite(array).all():
        raise ValueError("values must all be finite")
    mean = float(array.mean())
    sd = float(array.std(ddof=1))
    df = int(array.size - 1)
    if df in T_CRITICAL_975:
        critical = T_CRITICAL_975[df]
    else:
        available = sorted(T_CRITICAL_975)
        lower = max(value for value in available if value < df)
        upper_candidates = [value for value in available if value > df]
        critical = (
            T_CRITICAL_975[upper_candidates[0]]
            if upper_candidates
            else 1.959963985
        )
        if lower >= 30:
            critical = 1.959963985
    half_width = critical * sd / math.sqrt(array.size)
    return {
        "n": int(array.size),
        "mean": mean,
        "sample_sd": sd,
        "standard_error": sd / math.sqrt(array.size),
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
        "t_critical": critical,
        "df": df,
    }
