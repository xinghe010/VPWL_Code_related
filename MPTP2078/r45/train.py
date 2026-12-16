"""Train or evaluate a new reference run. Outputs are always written to a new directory."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import torch
from journal_r45_replay import digest, object_digest
from r45_data import Corpus, ROOT
from r45_model import R45Model, pack, symbol

MASKS = {"none": (), "unification": (3,), "complement": (4,), "equality": (6, 7),
         "strict": (3, 4, 6, 7), "structural": (0, 1, 2, 5)}
FORMAT = "vpwl-r45-reference-1"


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def batches(corpus, rows, vocab, args, masked=()):
    for start in range(0, len(rows), args.batch_size):
        part = rows[start:start + args.batch_size]
        graphs = [(corpus.graph(q), corpus.graph(p)) for q, p, _ in part]
        labels = torch.tensor([y for _, _, y in part], device=args.device)
        yield pack(graphs, vocab, args.device, masked), labels


def metrics(rows, scores):
    by_query = defaultdict(list)
    correct = positives = predicted = hits = 0
    for (q, p, label), score in zip(rows, scores, strict=True):
        by_query[q].append((p, label, score))
        correct += int((score > 0) == label)
        predicted += int(score > 0)
        positives += label
        hits += int(score > 0 and label == 1)
    reciprocal = []
    for items in by_query.values():
        ranked = sorted(items, key=lambda x: (-x[2], x[0]))
        ranks = [i for i, (_, y, _) in enumerate(ranked, 1) if y]
        if len(items) >= 2 and ranks:
            reciprocal.append(1 / ranks[0])
    return dict(pairs=len(rows), accuracy=correct / len(rows),
                precision=hits / max(predicted, 1), recall=hits / max(positives, 1),
                f1=2 * hits / max(predicted + positives, 1), queries=len(reciprocal),
                mrr=sum(reciprocal) / len(reciprocal) if reciprocal else None)


@torch.no_grad()
def evaluate(model, corpus, rows, vocab, args, masked=()):
    model.eval()
    scores = []
    for batch, _ in batches(corpus, rows, vocab, args, masked):
        logits = model(batch)
        scores.extend((logits[:, 1] - logits[:, 0]).tolist())
    return metrics(rows, scores), scores


def train(corpus, splits, identity, args):
    train_rows = list(splits["train"])
    names = sorted({name for q, p, _ in train_rows for name in (q, p)})
    symbols = sorted({symbol(v) for name in names for v in corpus.graph(name)})
    vocab = {key: i for i, key in enumerate(symbols, 1)}
    config = dict(width=args.width, rank=args.rank, layers=args.layers, type_dim=16, dropout=0.1)
    model = R45Model(len(vocab) + 1, **config).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best = -1
    selected = args.out / "best_validation_acc.pt"
    rng = random.Random(args.seed)
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(train_rows)
        model.train()
        for batch, labels in batches(corpus, train_rows, vocab, args):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(batch), labels)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Invalid loss in epoch {epoch}")
            loss.backward()
            optimizer.step()
        validation, _ = evaluate(model, corpus, splits["valid"], vocab, args)
        with (args.out / "validation.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(dict(epoch=epoch, **validation)) + "\n")
        print(f"epoch={epoch} validation accuracy={validation['accuracy']:.5f}", flush=True)
        if validation["accuracy"] > best:
            best = validation["accuracy"]
            state = dict(format=FORMAT, epoch=epoch, config=config, vocab=vocab, inputs=identity,
                         seed=args.seed, weights=model.state_dict())
            temporary = selected.with_suffix(".tmp")
            torch.save(state, temporary)
            temporary.replace(selected)
    return selected


def run(args):
    torch.manual_seed(args.seed)
    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    corpus = Corpus(args.data)
    if args.smoke:
        rows = corpus.rows("train")
        splits = dict(train=rows[:32], valid=rows[32:48], test=rows[48:64])
    else:
        splits = {key: corpus.rows(key) for key in ("train", "valid", "test")}
    if not all(splits.values()):
        raise ValueError("Missing data partition")
    identity = {key: object_digest(rows) for key, rows in splits.items()}
    identity["statements"] = digest(args.data / "statements")
    args.out.mkdir(parents=True, exist_ok=False)
    source = {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")}
    save_json(args.out / "run.json", dict(implementation=FORMAT, source=source, inputs=identity,
                                         args={k: str(v) for k, v in vars(args).items()}))
    checkpoint = args.checkpoint or train(corpus, splits, identity, args)
    state = torch.load(checkpoint, weights_only=True, map_location=args.device)
    if state.get("format") != FORMAT or state.get("inputs") != identity:
        raise ValueError("Expected a matching reference model and split")
    vocab = state["vocab"]
    model = R45Model(len(vocab) + 1, **state["config"]).to(args.device)
    model.load_state_dict(state["weights"])
    test = splits["test"]
    result, scores = evaluate(model, corpus, test, vocab, args, MASKS[args.mask])
    report = dict(implementation=FORMAT, smoke=args.smoke, seed=state["seed"], best_epoch=state["epoch"],
                  mask=args.mask, checkpoint_sha256=digest(checkpoint), **result)
    save_json(args.out / "predictions.json", [dict(q=q, p=p, label=y, score=s)
                                              for (q, p, y), s in zip(test, scores, strict=True)])
    save_json(args.out / "summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Evaluate an existing reference checkpoint")
    parser.add_argument("--mask", choices=MASKS, default="none")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--smoke", action="store_true", help="One epoch on training-only excerpts")
    args = parser.parse_args()
    if args.smoke:
        args.epochs = 1
    if min(args.batch_size, args.epochs, args.rank, args.width, args.layers) < 1:
        parser.error("Sizes and epochs must be positive")
    if args.mask != "none" and not args.checkpoint:
        parser.error("Use --checkpoint to mask a fitted reference model")
    run(args)
