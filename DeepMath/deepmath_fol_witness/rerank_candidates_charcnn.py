import argparse
import json
import os
import os.path as osp
from collections import OrderedDict

import torch

from .charcnn_baseline import DeepMathCharCNN
from .io import load_statements


class EncodingCache:
    def __init__(self, statements, vocab, max_len, capacity=100000):
        self.statements = statements
        self.vocab = vocab
        self.max_len = max_len
        self.capacity = capacity
        self.cache = OrderedDict()

    def get(self, name):
        if name in self.cache:
            value = self.cache.pop(name)
            self.cache[name] = value
            return value
        text = self.statements[name]
        value = torch.zeros(self.max_len, dtype=torch.long)
        encoded = [
            self.vocab.get(char, 1) for char in text[: self.max_len]
        ]
        if encoded:
            value[: len(encoded)] = torch.tensor(encoded, dtype=torch.long)
        self.cache[name] = value
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return value


def _load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def main():
    parser = argparse.ArgumentParser(
        description="Stream DeepMath-style CharCNN reranking over JSONL candidates."
    )
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--candidates_jsonl", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--statements_file", default="statements_all")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--cache_size", type=int, default=100000)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    checkpoint = _load(args.checkpoint)
    saved = checkpoint["args"]
    vocab = checkpoint["vocab"]
    max_len = int(saved["max_len"])
    output_dim = int(saved["output_dim"])
    model = DeepMathCharCNN(len(vocab), output_dim=output_dim, dropout=0.0)
    model.load_state_dict(checkpoint["state_dict"])
    device = torch.device(args.device)
    model.to(device).eval()
    statements = load_statements(
        osp.join(args.data_root, args.statements_file)
    )
    cache = EncodingCache(
        statements, vocab, max_len, capacity=args.cache_size
    )
    partial = args.output_jsonl + ".partial"
    completed = set()
    if args.resume and osp.isfile(partial):
        with open(partial, "r", encoding="utf-8") as handle:
            completed = {
                json.loads(line)["problem"] for line in handle if line.strip()
            }
    mode = "a" if completed else "w"
    os.makedirs(osp.dirname(args.output_jsonl), exist_ok=True)
    processed = len(completed)
    with open(partial, mode, encoding="utf-8") as output, open(
        args.candidates_jsonl, "r", encoding="utf-8"
    ) as source:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            if record["problem"] in completed:
                continue
            conjecture = cache.get(record["conjecture"])
            scored = []
            for start in range(0, len(record["items"]), args.batch_size):
                chunk = record["items"][start : start + args.batch_size]
                premise_batch = torch.stack([
                    cache.get(item["premise"]) for item in chunk
                ]).to(device)
                conjecture_batch = conjecture.unsqueeze(0).expand(
                    len(chunk), -1
                ).to(device)
                with torch.no_grad():
                    scores = torch.softmax(
                        model(conjecture_batch, premise_batch), dim=1
                    )[:, 1].cpu().tolist()
                scored.extend(
                    {**item, "score": float(score)}
                    for item, score in zip(chunk, scores)
                )
            record["items"] = sorted(
                scored,
                key=lambda item: (-item["score"], item["premise"]),
            )
            record["checkpoint"] = args.checkpoint
            record["method"] = "deepmath_style_charcnn"
            output.write(json.dumps(record) + "\n")
            output.flush()
            processed += 1
            print(
                f"[charcnn-rerank] problems={processed} "
                f"current={record['problem']}",
                flush=True,
            )
    os.replace(partial, args.output_jsonl)


if __name__ == "__main__":
    main()
