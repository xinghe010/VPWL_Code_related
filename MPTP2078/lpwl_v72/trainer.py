import time

import torch


def _run(loader, model, device, optimizer=None, collect_predictions=False):
    train = optimizer is not None
    model.train(train)
    total_loss = 0.0
    total_correct = 0
    total = 0
    y_true, y_pred, scores = [], [], []
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch in loader:
            batch = batch.to(device)
            if train:
                optimizer.zero_grad()
            loss = model(batch)
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += float(loss.item()) * batch.num_graphs
            total_correct += model.corrects
            total += batch.num_graphs
            if collect_predictions:
                logits = model.last_logits
                y_true.extend(batch.y.detach().cpu().tolist())
                y_pred.extend(logits.argmax(dim=1).detach().cpu().tolist())
                scores.extend(
                    torch.softmax(logits, dim=1)[:, 1].detach().cpu().tolist()
                )
    result = {
        "loss": total_loss / max(1, total),
        "acc": total_correct / max(1, total),
        "n": total,
    }
    if collect_predictions:
        result.update({"y_true": y_true, "y_pred": y_pred, "scores": scores})
    return result


def fit(model, train_loader, valid_loader, test_loader=None, *,
        device, epochs, lr, weight_decay=0.0, lr_step=10, lr_gamma=0.5,
        log_path=None, ckpt_path=None):
    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=lr_step, gamma=lr_gamma
    )
    history = {"train": [], "valid": []}
    best_val = -1.0
    best_state = None
    best_epoch = -1

    for epoch in range(epochs):
        started = time.time()
        train_result = _run(train_loader, model, device, optimizer)
        valid_result = _run(valid_loader, model, device)
        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        history["train"].append(train_result)
        history["valid"].append(valid_result)
        message = (
            f"[ep {epoch:03d}] tr loss {train_result['loss']:.4f} "
            f"acc {train_result['acc']:.4f} | "
            f"val loss {valid_result['loss']:.4f} "
            f"acc {valid_result['acc']:.4f} | "
            f"lr {current_lr:.3e} | {time.time() - started:.1f}s"
        )
        print(message, flush=True)
        if log_path:
            with open(log_path, "a", encoding="utf-8") as handle:
                handle.write(message + "\n")

        if valid_result["acc"] > best_val:
            best_val = valid_result["acc"]
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            if ckpt_path:
                torch.save(best_state, ckpt_path)

    if best_state is None:
        raise RuntimeError("training completed without a checkpoint")
    model.load_state_dict(best_state)
    final_test = None
    test_evaluations = 0
    if test_loader is not None:
        final_test = _run(
            test_loader, model, device, collect_predictions=True
        )
        test_evaluations = 1
    return {
        "history": history,
        "best_val": best_val,
        "best_epoch": best_epoch,
        "selection_metric": "validation_accuracy",
        "test_evaluations": test_evaluations,
        "final_test": final_test,
    }
