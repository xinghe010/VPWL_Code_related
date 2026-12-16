import os
import time

import torch
import torch.nn.functional as F

from .statistics_utils import ranking_metrics


def _pairwise_ranking_loss(logits, labels, group_ids, pair_weights=None, margin=0.2):
    scores = logits[:, 1] - logits[:, 0]
    losses = []
    unique_groups = torch.unique(group_ids)
    for gid in unique_groups:
        mask = group_ids == gid
        g_scores = scores[mask]
        g_labels = labels[mask]
        g_weights = pair_weights[mask] if pair_weights is not None else None
        pos_idx = torch.nonzero(g_labels == 1, as_tuple=False).flatten()
        neg_idx = torch.nonzero(g_labels == 0, as_tuple=False).flatten()
        if pos_idx.numel() == 0 or neg_idx.numel() == 0:
            continue
        pos_scores = g_scores[pos_idx].unsqueeze(1)
        neg_scores = g_scores[neg_idx].unsqueeze(0)
        margin_term = margin - (pos_scores - neg_scores)
        pair_loss = torch.clamp(margin_term, min=0.0)
        if g_weights is not None:
            pos_w = g_weights[pos_idx].unsqueeze(1)
            pair_loss = pair_loss * pos_w
        losses.append(pair_loss.mean())
    if not losses:
        return logits.new_tensor(0.0)
    return torch.stack(losses).mean()


def _multi_positive_listwise_loss(logits, labels, group_ids, temperature=1.0):
    if temperature <= 0:
        raise ValueError("listwise temperature must be positive")
    scores = (logits[:, 1] - logits[:, 0]) / temperature
    losses = []
    for gid in torch.unique(group_ids):
        mask = group_ids == gid
        group_scores = scores[mask]
        group_labels = labels[mask]
        positive_scores = group_scores[group_labels == 1]
        if positive_scores.numel() == 0 or positive_scores.numel() == group_scores.numel():
            continue
        losses.append(
            torch.logsumexp(group_scores, dim=0)
            - torch.logsumexp(positive_scores, dim=0)
        )
    if not losses:
        return logits.new_tensor(0.0)
    return torch.stack(losses).mean()


def _run(loader, model, device, optimizer=None, ranking_weight=0.0,
         ranking_margin=0.2, ranking_loss="margin", listwise_temperature=1.0,
         amp=False, scaler=None, collect_predictions=True):
    if ranking_loss not in {"margin", "listwise", "none"}:
        raise ValueError(f"unknown ranking loss: {ranking_loss}")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.time()
    train = optimizer is not None
    model.train(train)
    total_loss = torch.zeros((), device=device)
    total_correct = torch.zeros((), device=device, dtype=torch.long)
    total = 0
    y_true, y_pred, scores, group_ids = [], [], [], []
    amp_enabled = bool(amp and device.type == "cuda")
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            if train:
                optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                _ = model(batch)
                logits = model.last_logits
                ce = F.cross_entropy(logits, batch.y, reduction="none")
                pair_weights = getattr(batch, "pair_weight", None)
                if pair_weights is not None:
                    ce = (ce * pair_weights.view(-1)).mean()
                else:
                    ce = ce.mean()
                loss = ce
                if ranking_weight > 0 and ranking_loss != "none" and hasattr(batch, "group_id"):
                    if ranking_loss == "listwise":
                        rank_loss = _multi_positive_listwise_loss(
                            logits,
                            batch.y,
                            batch.group_id.view(-1),
                            temperature=listwise_temperature,
                        )
                    else:
                        rank_loss = _pairwise_ranking_loss(
                            logits,
                            batch.y,
                            batch.group_id.view(-1),
                            pair_weights.view(-1) if pair_weights is not None else None,
                            margin=ranking_margin,
                        )
                    loss = loss + ranking_weight * rank_loss
            if train:
                if scaler is not None and amp_enabled:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if scaler is not None and amp_enabled:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
            total_loss += loss.detach() * batch.num_graphs
            predictions = logits.argmax(dim=1)
            total_correct += (predictions == batch.y).sum().detach()
            total += batch.num_graphs
            if collect_predictions:
                y_true.append(batch.y.detach())
                y_pred.append(predictions.detach())
                scores.append(torch.softmax(logits, dim=1)[:, 1].detach())
                if hasattr(batch, "group_id"):
                    group_ids.append(batch.group_id.view(-1).detach())

    def as_list(chunks):
        return torch.cat(chunks).cpu().tolist() if chunks else []

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.time() - started
    return {
        "loss": float((total_loss / max(1, total)).item()),
        "acc": float((total_correct.float() / max(1, total)).item()),
        "seconds": seconds,
        "examples_per_second": total / max(seconds, 1e-12),
        "y_true": as_list(y_true),
        "y_pred": as_list(y_pred),
        "scores": as_list(scores),
        "group_ids": as_list(group_ids),
    }


def fit(model, train_loader, valid_loader, test_loader, *,
        device, epochs, lr, weight_decay=0.0, lr_step=10, lr_gamma=0.5,
        log_path=None, ckpt_path=None,
        ranking_weight=0.0, ranking_margin=0.2, ranking_loss="margin",
        listwise_temperature=1.0, amp=False, test_every=0,
        state_path=None, resume=False, patience=0):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=lr_step, gamma=lr_gamma)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(amp and device.type == "cuda"))
    history = {"train": [], "valid": [], "test": []}
    best_val = -1.0
    best_val_metric = "acc"
    best_epoch = -1
    start_epoch = 0
    epochs_without_improvement = 0

    if resume and state_path and os.path.isfile(state_path):
        state = torch.load(state_path, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if state.get("scaler") is not None:
            scaler.load_state_dict(state["scaler"])
        history = state.get("history", history)
        best_val = float(state.get("best_val", best_val))
        best_val_metric = state.get("best_val_metric", best_val_metric)
        best_epoch = int(state.get("best_epoch", best_epoch))
        start_epoch = int(state.get("next_epoch", 0))
        epochs_without_improvement = int(state.get("epochs_without_improvement", 0))
        print(f"[resume] state={state_path} next_epoch={start_epoch}", flush=True)

    for ep in range(start_epoch, epochs):
        t0 = time.time()
        tr = _run(
            train_loader, model, device, optimizer,
            ranking_weight=ranking_weight,
            ranking_margin=ranking_margin,
            ranking_loss=ranking_loss,
            listwise_temperature=listwise_temperature,
            amp=amp,
            scaler=scaler,
            collect_predictions=False,
        )
        vl = _run(
            valid_loader, model, device,
            ranking_weight=0.0,
            ranking_loss="none",
            amp=amp,
        )
        ts = None
        if test_every > 0 and (ep + 1) % test_every == 0:
            ts = _run(
                test_loader, model, device,
                ranking_weight=0.0,
                ranking_loss="none",
                amp=amp,
            )
        scheduler.step()
        vl_rank = {}
        if vl.get("group_ids"):
            vl_rank = ranking_metrics(
                vl["y_true"],
                vl["scores"],
                vl["group_ids"],
                include_empty=True,
            )
        select_score = vl_rank.get("mrr", vl["acc"])
        select_name = "mrr" if "mrr" in vl_rank else "acc"
        for d in (tr, vl):
            d.pop("y_true", None)
            d.pop("y_pred", None)
            d.pop("scores", None)
            d.pop("group_ids", None)
        history["train"].append(tr)
        history["valid"].append({**vl, **({"mrr": vl_rank["mrr"], "ndcg": vl_rank["ndcg"]} if vl_rank else {})})
        if ts is not None:
            for key in ("y_true", "y_pred", "scores", "group_ids"):
                ts.pop(key, None)
            history["test"].append({"epoch": ep, **ts})
        msg = (
            f"[ep {ep:03d}] tr loss {tr['loss']:.4f} acc {tr['acc']:.4f} | "
            f"val acc {vl['acc']:.4f}"
            + (f" mrr {vl_rank['mrr']:.4f}" if vl_rank else "")
            + (f" | test acc {ts['acc']:.4f}" if ts is not None else "")
            + f" | train {tr['seconds']:.1f}s val {vl['seconds']:.1f}s total {time.time() - t0:.1f}s"
        )
        print(msg, flush=True)
        if log_path:
            with open(log_path, "a", encoding="utf-8") as handle:
                handle.write(msg + "\n")
        improved = select_score > best_val
        if improved:
            best_val = select_score
            best_val_metric = select_name
            best_epoch = ep
            epochs_without_improvement = 0
            if ckpt_path:
                torch.save(model.state_dict(), ckpt_path)
        else:
            epochs_without_improvement += 1

        if state_path:
            state = {
                "next_epoch": ep + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "history": history,
                "best_val": best_val,
                "best_val_metric": best_val_metric,
                "best_epoch": best_epoch,
                "epochs_without_improvement": epochs_without_improvement,
            }
            tmp_path = state_path + ".tmp"
            torch.save(state, tmp_path)
            os.replace(tmp_path, state_path)

        if patience > 0 and epochs_without_improvement >= patience:
            print(
                f"[early-stop] epoch={ep} patience={patience} best_epoch={best_epoch}",
                flush=True,
            )
            break

    if ckpt_path and os.path.isfile(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
    final = _run(
        test_loader, model, device,
        ranking_weight=0.0,
        ranking_loss="none",
        amp=amp,
    )
    return {"history": history, "best_val": best_val, "best_epoch": best_epoch,
            "best_val_metric": best_val_metric, "final_test": final}
