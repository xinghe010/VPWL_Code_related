import argparse
import hashlib
import json
import math
import os
import os.path as osp
import random
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .io import load_statements
from .statistics_utils import (
    binary_metrics,
    grouped_bootstrap_ci,
    ranking_metrics,
)


def _load_examples(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def _build_vocab(statements):
    characters = sorted({char for text in statements.values() for char in text})
    return {"<PAD>": 0, "<UNK>": 1, **{
        char: index + 2 for index, char in enumerate(characters)
    }}


class TextPairDataset(Dataset):
    def __init__(self, examples, statements, vocab, max_len):
        self.examples = examples
        self.statements = statements
        self.vocab = vocab
        self.max_len = max_len
        group_map = {}
        self.group_ids = []
        for example in examples:
            conjecture = example["conj_name"]
            if conjecture not in group_map:
                group_map[conjecture] = len(group_map)
            self.group_ids.append(group_map[conjecture])

    def __len__(self):
        return len(self.examples)

    def _encode(self, name):
        text = self.statements[name]
        output = torch.zeros(self.max_len, dtype=torch.long)
        encoded = [
            self.vocab.get(char, 1) for char in text[: self.max_len]
        ]
        if encoded:
            output[: len(encoded)] = torch.tensor(encoded, dtype=torch.long)
        return output

    def __getitem__(self, index):
        example = self.examples[index]
        conjecture = example["conj_name"]
        return {
            "conjecture": self._encode(conjecture),
            "premise": self._encode(example["prem_name"]),
            "label": torch.tensor(int(example["label"]), dtype=torch.long),
            "pair_weight": torch.tensor(
                float(example.get("pair_weight", 1.0)), dtype=torch.float
            ),
            "group_id": torch.tensor(
                self.group_ids[index], dtype=torch.long
            ),
            "raw_example_id": torch.tensor(index, dtype=torch.long),
        }


class CharCNNEncoder(nn.Module):
    def __init__(self, vocab_size, embedding_dim=80, output_dim=1024):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.conv1 = nn.Conv1d(
            embedding_dim, 128, kernel_size=5, stride=2, padding=2
        )
        self.conv2 = nn.Conv1d(
            128, output_dim, kernel_size=5, stride=1, padding=2
        )

    def forward(self, tokens):
        values = self.embedding(tokens).transpose(1, 2)
        values = F.relu(self.conv1(values))
        values = F.relu(self.conv2(values))
        return values.max(dim=2).values


class DeepMathCharCNN(nn.Module):
    def __init__(self, vocab_size, output_dim=1024, dropout=0.1):
        super().__init__()
        self.conjecture_encoder = CharCNNEncoder(vocab_size, output_dim=output_dim)
        self.premise_encoder = CharCNNEncoder(vocab_size, output_dim=output_dim)
        self.classifier = nn.Sequential(
            nn.Linear(2 * output_dim, output_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim, 2),
        )

    def forward(self, conjecture, premise):
        left = self.conjecture_encoder(conjecture)
        right = self.premise_encoder(premise)
        return self.classifier(torch.cat([left, right], dim=1))


def _run(loader, model, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total_loss = 0.0
    y_true, y_pred, scores, groups, raw_ids = [], [], [], [], []
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch in loader:
            conjecture = batch["conjecture"].to(device)
            premise = batch["premise"].to(device)
            labels = batch["label"].to(device)
            if train:
                optimizer.zero_grad()
            logits = model(conjecture, premise)
            losses = F.cross_entropy(logits, labels, reduction="none")
            if train:
                losses = losses * batch["pair_weight"].to(device)
            loss = losses.mean()
            if train:
                loss.backward()
                optimizer.step()
            total_loss += float(loss.item()) * labels.size(0)
            probabilities = torch.softmax(logits, dim=1)[:, 1]
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())
            scores.extend(probabilities.cpu().tolist())
            groups.extend(batch["group_id"].tolist())
            raw_ids.extend(batch["raw_example_id"].tolist())
    return {
        "loss": total_loss / max(1, len(y_true)),
        "y_true": y_true,
        "y_pred": y_pred,
        "scores": scores,
        "group_ids": groups,
        "raw_example_ids": raw_ids,
    }


def _make_loader(examples, statements, vocab, args, shuffle=False):
    dataset = TextPairDataset(examples, statements, vocab, args.max_len)
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
    )


def _train(args):
    _seed_everything(args.seed)
    os.makedirs(args.results_dir, exist_ok=True)
    train_path = osp.join(args.data_root, "train", "raw", "train.json")
    valid_path = osp.join(args.data_root, "valid", "raw", "valid.json")
    test_path = osp.join(args.data_root, "test", "raw", "test.json")
    statements_path = osp.join(args.data_root, "statements")
    statements = load_statements(statements_path)
    train_examples = _load_examples(train_path)
    valid_examples = _load_examples(valid_path)
    test_examples = _load_examples(test_path)
    vocab = _build_vocab(statements)
    train_loader = _make_loader(
        train_examples, statements, vocab, args, shuffle=True
    )
    valid_loader = _make_loader(valid_examples, statements, vocab, args)
    test_loader = _make_loader(test_examples, statements, vocab, args)
    device = torch.device(args.device)
    model = DeepMathCharCNN(
        len(vocab), output_dim=args.output_dim, dropout=args.dropout
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    best_val_acc = -math.inf
    best_state = None
    best_epoch = -1
    for epoch in range(args.epochs):
        train_result = _run(train_loader, model, device, optimizer)
        valid_result = _run(valid_loader, model, device)
        valid_ranking = ranking_metrics(
            valid_result["y_true"],
            valid_result["scores"],
            valid_result["group_ids"],
            ks=args.ks,
        )
        print(
            f"[charcnn ep {epoch:03d}] loss={train_result['loss']:.4f} "
            f"val_acc={binary_metrics(valid_result['y_true'], valid_result['y_pred'])['acc']:.4f} "
            f"val_mrr={valid_ranking['mrr']:.4f}",
            flush=True,
        )
        valid_acc = binary_metrics(
            valid_result["y_true"], valid_result["y_pred"]
        )["acc"]
        if valid_acc > best_val_acc:
            best_val_acc = valid_acc
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
    model.load_state_dict(best_state)
    test_result = _run(test_loader, model, device)
    binary = binary_metrics(
        test_result["y_true"], test_result["y_pred"], test_result["scores"]
    )
    ranking = ranking_metrics(
        test_result["y_true"],
        test_result["scores"],
        test_result["group_ids"],
        ks=args.ks,
    )
    confidence = grouped_bootstrap_ci(
        test_result["y_true"],
        test_result["y_pred"],
        test_result["scores"],
        test_result["group_ids"],
        ks=args.ks,
        n_boot=args.bootstrap,
        seed=args.seed,
    )
    checkpoint = osp.join(args.results_dir, f"{args.tag}.pt")
    torch.save(
        {"state_dict": best_state, "vocab": vocab, "args": vars(args)},
        checkpoint,
    )
    summary = {
        "variant": args.tag,
        "protocol": {
            "task": "pairwise_binary_classification",
            "objective": "cross_entropy",
            "checkpoint_selection": "validation_accuracy",
            "test_access": "once_after_checkpoint_selection",
        },
        "args": vars(args),
        "best_epoch": best_epoch,
        "best_selection_value": best_val_acc,
        "selection_metric": "acc",
        "final_test": {**binary, "loss": test_result["loss"]},
        "ranking": ranking,
        "bootstrap_ci": confidence,
        "bootstrap_unit": "conjecture_group",
        "test_evaluations": 1,
        "test_split": {
            "path": osp.abspath(test_path),
            "sha256": _sha256(test_path),
        },
        "source_files": {
            "statements": {
                "path": osp.abspath(statements_path),
                "sha256": _sha256(statements_path),
            },
            "split_train": {
                "path": osp.abspath(train_path),
                "sha256": _sha256(train_path),
            },
            "split_valid": {
                "path": osp.abspath(valid_path),
                "sha256": _sha256(valid_path),
            },
            "split_test": {
                "path": osp.abspath(test_path),
                "sha256": _sha256(test_path),
            },
        },
    }
    if args.protocol_manifest:
        summary["protocol_manifest"] = {
            "path": osp.abspath(args.protocol_manifest),
            "sha256": _sha256(args.protocol_manifest),
        }
    with open(
        osp.join(args.results_dir, f"{args.tag}_summary.json"),
        "w", encoding="utf-8",
    ) as handle:
        json.dump(summary, handle, indent=2)
    with open(
        osp.join(args.results_dir, f"{args.tag}_preds.json"),
        "w", encoding="utf-8",
    ) as handle:
        json.dump(
            {
                **test_result,
                "test_split_sha256": summary["test_split"]["sha256"],
                "test_split_path": summary["test_split"]["path"],
                "test_evaluations": 1,
                "protocol_manifest_sha256": (
                    summary.get("protocol_manifest", {}).get("sha256")
                ),
            },
            handle,
        )
    print(f"[charcnn] checkpoint={checkpoint}")


def _export(args):
    statements = load_statements(osp.join(args.data_root, "statements"))
    examples = _load_examples(
        osp.join(args.data_root, args.split, "raw", f"{args.split}.json")
    )
    try:
        checkpoint = torch.load(
            args.checkpoint, map_location="cpu", weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(args.checkpoint, map_location="cpu")
    vocab = checkpoint["vocab"]
    saved_args = checkpoint["args"]
    args.max_len = int(saved_args["max_len"])
    args.output_dim = int(saved_args["output_dim"])
    loader = _make_loader(examples, statements, vocab, args)
    model = DeepMathCharCNN(
        len(vocab), output_dim=args.output_dim, dropout=0.0
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(args.device)
    result = _run(loader, model, torch.device(args.device))
    grouped = defaultdict(list)
    for score, label, raw_id in zip(
        result["scores"], result["y_true"], result["raw_example_ids"]
    ):
        example = examples[raw_id]
        grouped[example["problem"]].append({
            "premise": example["prem_name"],
            "score": score,
            "label": int(label),
        })
    output = {
        "method": "deepmath_style_charcnn",
        "split": args.split,
        "checkpoint": args.checkpoint,
        "rankings": {
            problem: sorted(items, key=lambda item: item["score"], reverse=True)
            for problem, items in grouped.items()
        },
    }
    os.makedirs(osp.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)
    print(f"[charcnn] rankings={args.output_json}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "export"], required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--results_dir", default="./results/charcnn")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--output_json", default="")
    parser.add_argument("--split", default="test_all")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_len", type=int, default=2048)
    parser.add_argument("--output_dim", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument(
        "--ks", nargs="+", type=int,
        default=[32, 64, 128, 256, 512, 1024],
    )
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--pin_memory", action="store_true")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--tag", default="deepmath_charcnn")
    parser.add_argument("--protocol_manifest", default="")
    args = parser.parse_args()
    if args.mode == "train":
        _train(args)
    else:
        if not args.checkpoint or not args.output_json:
            parser.error("export mode requires --checkpoint and --output_json")
        _export(args)


if __name__ == "__main__":
    main()
