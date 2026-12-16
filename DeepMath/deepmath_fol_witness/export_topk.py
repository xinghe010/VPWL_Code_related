import argparse
import os
import os.path as osp

from .io import read_json, write_json


def main():
    parser = argparse.ArgumentParser(description="Export theorem-level Top-K premise lists from ranking JSON.")
    parser.add_argument("--rankings_json", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--ks", nargs="+", type=int, default=[32, 64, 128, 256, 512, 1024])
    args = parser.parse_args()

    payload = read_json(args.rankings_json)
    os.makedirs(args.output_dir, exist_ok=True)
    rankings = payload["rankings"]

    for k in args.ks:
        topk_payload = {
            "split": payload.get("split"),
            "method": payload.get("method", "model"),
            "k": k,
            "topk": {
                problem: items[:k]
                for problem, items in rankings.items()
            },
        }
        out_path = osp.join(args.output_dir, f"top{k}.json")
        write_json(topk_payload, out_path)
        print(f"[topk] wrote {out_path} problems={len(rankings)}")


if __name__ == "__main__":
    main()
