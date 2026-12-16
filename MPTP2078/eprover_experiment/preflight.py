import argparse
import json
import os
import platform
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

from lpwl_v72.utils import load_pickle

from .common import atomic_write_json, sha256_file, verify_frozen_method
from .model_io import build_model, resolve_model_spec, select_validation_checkpoint
from .mptp import parse_problem, problem_corpus_sha256
from .rank import FormulaPairEncoder
from .evaluate import eprover_version


def build_parser():
    parser = argparse.ArgumentParser(description="Preflight the LPWL E Prover experiment.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--chainy-dir", required=True)
    parser.add_argument("--test-problems", required=True)
    parser.add_argument("--eprover-bin", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--binary-results-root", default=None)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--variable-policy", default="auto")
    parser.add_argument("--output-json", default=None)
    parser.add_argument(
        "--parse-limit",
        type=int,
        default=0,
        help="0 parses all listed problems; positive values are smoke-test only",
    )
    return parser


def main():
    args = build_parser().parse_args()
    data_root = Path(args.data_root)
    chainy_dir = Path(args.chainy_dir)
    test_problems = Path(args.test_problems)
    eprover_bin = Path(args.eprover_bin)
    if not data_root.is_dir():
        raise RuntimeError(f"data root not found: {data_root}")
    if not chainy_dir.is_dir():
        raise RuntimeError(f"chainy directory not found: {chainy_dir}")
    if not test_problems.is_file():
        raise RuntimeError(f"test problem list not found: {test_problems}")
    if not eprover_bin.is_file():
        raise RuntimeError(f"E Prover binary not found: {eprover_bin}")
    if os.name != "nt" and not os.access(eprover_bin, os.X_OK):
        raise RuntimeError(f"E Prover is not executable: {eprover_bin}")
    for path in (
        data_root / "node_dict.pkl",
        data_root / "statements",
        data_root / "train" / "raw" / "train.json",
        data_root / "valid" / "raw" / "valid.json",
    ):
        if not path.is_file():
            raise RuntimeError(f"required binary data file not found: {path}")

    if args.checkpoint:
        checkpoint = Path(args.checkpoint)
        selection = {"selection": "explicit checkpoint"}
    elif args.binary_results_root:
        selection = select_validation_checkpoint(args.binary_results_root)
        checkpoint = Path(selection["checkpoint"])
    else:
        raise RuntimeError("provide --checkpoint or --binary-results-root")
    if not checkpoint.is_file():
        raise RuntimeError(f"checkpoint not found: {checkpoint}")

    frozen_hashes = verify_frozen_method()
    node_dict = load_pickle(data_root / "node_dict.pkl")
    spec = resolve_model_spec(
        checkpoint, len(node_dict), variable_policy=args.variable_policy
    )
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    model = build_model(spec, device)
    encoder = FormulaPairEncoder(node_dict, spec["config"]["variable_policy"])
    print(
        f"[preflight] checkpoint={checkpoint} device={device} "
        f"variable_policy={spec['config']['variable_policy']}",
        flush=True,
    )

    from .common import load_json_or_jsonl

    problems = load_json_or_jsonl(test_problems)
    if isinstance(problems, dict):
        problems = list(problems)
    problems_to_parse = problems if args.parse_limit <= 0 else problems[:args.parse_limit]
    parsed = []
    first_problem = None
    for problem_name in problems_to_parse:
        problem = parse_problem(problem_name, chainy_dir)
        if first_problem is None:
            first_problem = problem
        parsed.append(
            {
                "problem": problem_name,
                "axioms": len(problem.axioms),
                "conjecture": problem.conjecture_name,
            }
        )
        if len(parsed) % 25 == 0 or len(parsed) == len(problems_to_parse):
            print(
                f"[preflight] parsed {len(parsed)}/{len(problems_to_parse)} problems",
                flush=True,
            )
    if first_problem is None:
        raise RuntimeError("test problem list is empty")
    with torch.no_grad():
        problem = first_problem
        pair = encoder.pair(
            problem.conjecture_formula, next(iter(problem.axioms.values()))
        )
        loader = DataLoader([pair], batch_size=1, follow_batch=["x_s", "x_t"])
        batch = next(iter(loader)).to(device)
        model(batch)

    payload = {
        "status": "ok",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": str(device),
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(checkpoint),
        "checkpoint_selection": selection,
        "model_config": spec["config"],
        "frozen_method_sha256": frozen_hashes,
        "data_root": str(data_root.resolve()),
        "node_dict_sha256": sha256_file(data_root / "node_dict.pkl"),
        "train_sha256": sha256_file(data_root / "train" / "raw" / "train.json"),
        "valid_sha256": sha256_file(data_root / "valid" / "raw" / "valid.json"),
        "test_problems_sha256": sha256_file(test_problems),
        "chainy_problem_corpus_sha256": problem_corpus_sha256(
            problems_to_parse, chainy_dir
        ),
        "eprover": str(eprover_bin.resolve()),
        "eprover_sha256": sha256_file(eprover_bin),
        "eprover_version": eprover_version(eprover_bin),
        "parsed_problem_count": len(parsed),
        "parsed_problem_preview": parsed[:5],
    }
    if args.output_json:
        atomic_write_json(payload, args.output_json)
    print(json.dumps(payload, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
