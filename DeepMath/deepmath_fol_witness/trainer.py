import time

import torch
import torch.nn.functional as F

from .statistics_utils import ranking_metrics


def _pairwise_ranking_loss(
    logits, labels, group_ids, pair_weights=None, margin=0.2
):
    scores = logits[:, 1] - logits[:, 0]
    losses = []
    for group_id in torch.unique(group_ids):
        mask = group_ids == group_id
        group_scores = scores[mask]
        group_labels = labels[mask]
        positive = group_scores[group_labels == 1]
        negative = group_scores[group_labels == 0]
        if positive.numel() == 0 or negative.numel() == 0:
            continue
        violation = margin - (
            positive.unsqueeze(1) - negative.unsqueeze(0)
        )
        pair_loss = torch.clamp(violation, min=0.0)
        if pair_weights is not None:
            group_weights = pair_weights[mask]
            pair_loss = pair_loss * group_weights[group_labels == 1].unsqueeze(1)
        losses.append(pair_loss.mean())
    if not losses:
        return logits.new_tensor(0.0)
    return torch.stack(losses).mean()


def _run(
    loader,
    model,
    device,
    optimizer=None,
    ranking_weight=0.0,
    ranking_margin=0.2,
):
    train = optimizer is not None
    model.train(train)
    total_loss = 0.0
    total_correct = 0
    total = 0
    rankable_batches = 0
    y_true, y_pred, scores, group_ids, raw_example_ids = [], [], [], [], []
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch in loader:
            batch = batch.to(device)
            if train:
                optimizer.zero_grad()
            _ = model(batch)
            per_example_ce = F.cross_entropy(
                model.last_logits, batch.y, reduction="none"
            )
            pair_weights = getattr(batch, "pair_weight", None)
            if train and pair_weights is not None:
                base_loss = (
                    per_example_ce * pair_weights.view(-1)
                ).mean()
            else:
                base_loss = per_example_ce.mean()
            loss = base_loss
            if train and ranking_weight > 0 and hasattr(batch, "group_id"):
                rank_loss = _pairwise_ranking_loss(
                    model.last_logits,
                    batch.y,
                    batch.group_id.view(-1),
                    pair_weights.view(-1) if pair_weights is not None else None,
                    margin=ranking_margin,
                )
                if rank_loss.item() > 0:
                    rankable_batches += 1
                loss = base_loss + ranking_weight * rank_loss
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += float(loss.item()) * batch.num_graphs
            total_correct += model.corrects
            total += batch.num_graphs
            logits = model.last_logits
            y_true.extend(batch.y.detach().cpu().tolist())
            y_pred.extend(logits.argmax(dim=1).detach().cpu().tolist())
            scores.extend(
                torch.softmax(logits, dim=1)[:, 1].detach().cpu().tolist()
            )
            if hasattr(batch, "group_id"):
                group_ids.extend(
                    batch.group_id.view(-1).detach().cpu().tolist()
                )
            if hasattr(batch, "raw_example_id"):
                raw_example_ids.extend(
                    batch.raw_example_id.view(-1).detach().cpu().tolist()
                )
    return {
        "loss": total_loss / max(1, total),
        "acc": total_correct / max(1, total),
        "y_true": y_true,
        "y_pred": y_pred,
        "scores": scores,
        "group_ids": group_ids,
        "raw_example_ids": raw_example_ids,
        "rankable_batches": rankable_batches,
    }


def fit(
    model,
    train_loader,
    valid_loader,
    test_loader,
    *,
    device,
    epochs,
    lr,
    weight_decay=0.0,
    lr_step=10,
    lr_gamma=0.5,
    log_path=None,
    ckpt_path=None,
    ranking_weight=0.0,
    ranking_margin=0.2,
    selection_metric="acc",
):
    if selection_metric not in {"acc", "mrr", "ndcg"}:
        raise ValueError(f"unsupported selection metric: {selection_metric}")
    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=lr_step, gamma=lr_gamma
    )
    history = {"train": [], "valid": []}
    best_selection_value = -1.0
    best_val = -1.0
    best_state = None
    best_epoch = -1
    for epoch in range(epochs):
        start = time.time()
        train_result = _run(
            train_loader,
            model,
            device,
            optimizer,
            ranking_weight=ranking_weight,
            ranking_margin=ranking_margin,
        )
        valid_result = _run(valid_loader, model, device)
        scheduler.step()

        valid_ranking = ranking_metrics(
            valid_result["y_true"],
            valid_result["scores"],
            valid_result["group_ids"],
        )
        valid_result["mrr"] = valid_ranking["mrr"]
        valid_result["ndcg"] = valid_ranking["ndcg"]
        selection_value = valid_result[selection_metric]

        for result in (train_result, valid_result):
            result.pop("y_true", None)
            result.pop("y_pred", None)
            result.pop("scores", None)
            result.pop("group_ids", None)
            result.pop("raw_example_ids", None)
        history["train"].append(train_result)
        history["valid"].append(valid_result)

        message = (
            f"[ep {epoch:03d}] tr loss {train_result['loss']:.4f} "
            f"acc {train_result['acc']:.4f} | val acc {valid_result['acc']:.4f} "
            f"mrr {valid_ranking['mrr']:.4f} ndcg {valid_ranking['ndcg']:.4f} | "
            f"rankable_batches {train_result['rankable_batches']} | "
            f"{time.time() - start:.1f}s"
        )
        print(message, flush=True)
        if log_path:
            with open(log_path, "a", encoding="utf-8") as handle:
                handle.write(message + "\n")
        if selection_value > best_selection_value:
            best_selection_value = selection_value
            best_val = valid_result["acc"]
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            if ckpt_path:
                torch.save(best_state, ckpt_path)
    if best_state is not None:
        model.load_state_dict(best_state)
    final = _run(test_loader, model, device)
    return {
        "history": history,
        "best_val": best_val,
        "best_epoch": best_epoch,
        "selection_metric": selection_metric,
        "best_selection_value": best_selection_value,
        "test_evaluations": 1,
        "final_test": final,
    }
