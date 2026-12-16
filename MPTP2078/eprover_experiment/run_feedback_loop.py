import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

from .common import (
    atomic_write_json,
    hash_payload,
    parse_k_values,
    sha256_file,
    verify_frozen_method,
)
from .evaluate import eprover_version
from .model_io import resolve_model_spec, select_validation_checkpoint
from .mptp import problem_corpus_sha256
from .common import load_json_or_jsonl
from lpwl_v72.utils import load_pickle


def _run_module(module, args):
    command = [sys.executable, "-m", module, *(str(item) for item in args)]
    print("[cmd] " + " ".join(shlex.quote(str(item)) for item in command), flush=True)
    subprocess.run(command, check=True)


def _existing_checkpoint_matches(path, summary_path, init_checkpoint, feedback_json):
    summary_path = Path(summary_path)
    if not Path(path).is_file() or not summary_path.is_file():
        return False
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return (
        summary.get("init_checkpoint_sha256") == sha256_file(init_checkpoint)
        and summary.get("feedback_json_sha256") == sha256_file(feedback_json)
        and summary.get("output_checkpoint_sha256") == sha256_file(path)
    )


def build_parser():
    parser = argparse.ArgumentParser(
        description="Run fixed-K MPTP2078 E Prover feedback rounds with current LPWL."
    )
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--chainy-dir", required=True)
    parser.add_argument("--test-problems", required=True)
    parser.add_argument("--eprover-bin", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--binary-results-root", default=None)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument(
        "--k-values", nargs="+", type=int, default=[64, 128, 256, 512, 1024]
    )
    parser.add_argument("--rank-topk", type=int, default=1024)
    parser.add_argument("--rank-batch-size", type=int, default=64)
    parser.add_argument("--eval-time-limit", type=int, default=10)
    parser.add_argument("--eval-memory-limit", type=int, default=10000)
    parser.add_argument("--eval-workers", type=int, default=4)
    parser.add_argument("--strategy", choices=("satauto", "auto", "none"), default="satauto")
    parser.add_argument("--feedback-epochs", type=int, default=20)
    parser.add_argument("--feedback-batch-size", type=int, default=32)
    parser.add_argument("--feedback-lr", type=float, default=1e-4)
    parser.add_argument("--feedback-weight-decay", type=float, default=1e-4)
    parser.add_argument("--replay-ratio", type=float, default=2.0)
    parser.add_argument("--hard-negative-ratio", type=float, default=1.0)
    parser.add_argument("--hard-negative-topn", type=int, default=256)
    parser.add_argument(
        "--feedback-source",
        choices=("first_success_k", "all_successful_k"),
        default="first_success_k",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", default="cuda"
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--variable-policy",
        choices=("auto", "legacy_index0", "shared_var_embedding"),
        default="auto",
    )
    parser.add_argument("--problem-limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    return parser


def main():
    args = build_parser().parse_args()
    if args.rounds <= 0:
        raise ValueError("rounds must be positive")
    k_values = parse_k_values(args.k_values)
    if args.rank_topk < max(k_values):
        raise ValueError("rank-topk must be at least the largest evaluated K")
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    if args.checkpoint:
        checkpoint = Path(args.checkpoint).resolve()
        selection = {"selection": "explicit checkpoint"}
    elif args.binary_results_root:
        selection = select_validation_checkpoint(args.binary_results_root)
        checkpoint = Path(selection["checkpoint"])
    else:
        raise RuntimeError("provide --checkpoint or --binary-results-root")
    if not checkpoint.is_file():
        raise RuntimeError(f"checkpoint not found: {checkpoint}")

    frozen_hashes = verify_frozen_method()
    data_root = Path(args.data_root)
    node_dict = load_pickle(data_root / "node_dict.pkl")
    spec = resolve_model_spec(
        checkpoint,
        len(node_dict),
        variable_policy=args.variable_policy,
    )
    resolved_variable_policy = spec["config"]["variable_policy"]
    resolved_dropout = spec["config"]["dropout"]
    protocol_problems = load_json_or_jsonl(args.test_problems)
    if isinstance(protocol_problems, dict):
        protocol_problems = list(protocol_problems)
    if args.problem_limit is not None:
        protocol_problems = protocol_problems[:args.problem_limit]
    protocol = {
        "schema_version": 1,
        "model": "current MPTP2078_AAAI_BINARY_CLASSIFICATION lpwl_v72",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": spec["checkpoint_sha256"],
        "checkpoint_selection": selection,
        "model_config": spec["config"],
        "data_root": str(data_root.resolve()),
        "data_node_dict_sha256": sha256_file(data_root / "node_dict.pkl"),
        "data_statements_sha256": sha256_file(data_root / "statements"),
        "data_train_sha256": sha256_file(data_root / "train" / "raw" / "train.json"),
        "data_valid_sha256": sha256_file(data_root / "valid" / "raw" / "valid.json"),
        "test_problems_sha256": sha256_file(args.test_problems),
        "chainy_problem_corpus_sha256": problem_corpus_sha256(
            protocol_problems, args.chainy_dir
        ),
        "eprover_bin": str(Path(args.eprover_bin).resolve()),
        "eprover_sha256": sha256_file(args.eprover_bin),
        "eprover_version": eprover_version(args.eprover_bin),
        "frozen_method_sha256": frozen_hashes,
        "rounds": args.rounds,
        "k_values": list(k_values),
        "rank_topk": args.rank_topk,
        "eval_time_limit": args.eval_time_limit,
        "eval_memory_limit": args.eval_memory_limit,
        "eval_workers": args.eval_workers,
        "strategy": args.strategy,
        "feedback_epochs": args.feedback_epochs,
        "feedback_batch_size": args.feedback_batch_size,
        "feedback_lr": args.feedback_lr,
        "feedback_weight_decay": args.feedback_weight_decay,
        "replay_ratio": args.replay_ratio,
        "hard_negative_ratio": args.hard_negative_ratio,
        "hard_negative_topn": args.hard_negative_topn,
        "feedback_source": args.feedback_source,
        "feedback_seed": args.seed,
        "variable_policy_argument": args.variable_policy,
        "resolved_variable_policy": resolved_variable_policy,
        "resolved_dropout": resolved_dropout,
        "problem_limit": args.problem_limit,
    }
    protocol["protocol_sha256"] = hash_payload(protocol)
    manifest_path = work_dir / "run_manifest.json"
    if manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("protocol_sha256") != protocol["protocol_sha256"]:
            raise RuntimeError(
                "existing work directory uses a different protocol; use a new work dir"
            )
    atomic_write_json(protocol, manifest_path)
    atomic_write_json(
        {
            "status": "running",
            "note": "E Prover test outcomes are used only to construct feedback, never checkpoint selection",
        },
        work_dir / "run_status.json",
    )

    current_checkpoint = checkpoint
    for round_index in range(1, args.rounds + 1):
        round_dir = work_dir / f"round_{round_index:02d}"
        round_dir.mkdir(parents=True, exist_ok=True)
        ranking_path = round_dir / "rankings_1024.json"
        rank_args = [
            "--checkpoint", current_checkpoint,
            "--data-root", args.data_root,
            "--chainy-dir", args.chainy_dir,
            "--test-problems", args.test_problems,
            "--output-json", ranking_path,
            "--topk", args.rank_topk,
            "--batch-size", args.rank_batch_size,
            "--device", args.device,
            "--variable-policy", resolved_variable_policy,
            "--dropout", resolved_dropout,
            "--resume",
        ]
        if args.problem_limit is not None:
            rank_args += ["--problem-limit", args.problem_limit]
        _run_module("eprover_experiment.rank", rank_args)

        fixed_dir = round_dir / "fixed_k"
        eval_args = [
            "--rankings", ranking_path,
            "--chainy-dir", args.chainy_dir,
            "--test-problems", args.test_problems,
            "--eprover-bin", args.eprover_bin,
            "--output-dir", fixed_dir,
            "--k-values", *k_values,
            "--time-limit", args.eval_time_limit,
            "--memory-limit", args.eval_memory_limit,
            "--strategy", args.strategy,
            "--workers", args.eval_workers,
            "--resume",
        ]
        if args.problem_limit is not None:
            eval_args += ["--problem-limit", args.problem_limit]
        _run_module("eprover_experiment.evaluate", eval_args)

        summary_args = [
            "--work-dir", work_dir,
            "--test-problems", args.test_problems,
            "--expected-rounds", args.rounds,
            "--k-values", *k_values,
        ]
        if args.problem_limit is not None:
            summary_args += ["--problem-limit", args.problem_limit]
        _run_module("eprover_experiment.summarize", summary_args)

        feedback_path = work_dir / "feedback" / f"feedback_through_round_{round_index:02d}.json"
        feedback_args = [
            "--work-dir", work_dir,
            "--through-round", round_index,
            "--base-train-json", Path(args.data_root) / "train" / "raw" / "train.json",
            "--output-json", feedback_path,
            "--k-values", *k_values,
            "--hard-negative-ratio", args.hard_negative_ratio,
            "--hard-negative-topn", args.hard_negative_topn,
            "--feedback-source", args.feedback_source,
        ]
        _run_module("eprover_experiment.build_feedback", feedback_args)

        atomic_write_json(
            {
                "round": round_index,
                "checkpoint": str(current_checkpoint),
                "checkpoint_sha256": sha256_file(current_checkpoint),
                "ranking": str(ranking_path),
                "evaluation": str(fixed_dir / "fixed_k_summary.json"),
                "feedback": str(feedback_path),
            },
            round_dir / "round_manifest.json",
        )

        if round_index < args.rounds:
            next_round = round_index + 1
            next_dir = work_dir / f"round_{next_round:02d}" / "feedback_train"
            next_checkpoint = work_dir / "checkpoints" / f"round_{next_round:02d}.pt"
            if not (
                args.resume
                and _existing_checkpoint_matches(
                    next_checkpoint,
                    next_dir / "feedback_train_summary.json",
                    current_checkpoint,
                    feedback_path,
                )
            ):
                train_args = [
                    "--init-checkpoint", current_checkpoint,
                    "--data-root", args.data_root,
                    "--chainy-dir", args.chainy_dir,
                    "--test-problems", args.test_problems,
                    "--feedback-json", feedback_path,
                    "--output-checkpoint", next_checkpoint,
                    "--output-dir", next_dir,
                    "--cache-root", work_dir / "feedback_cache",
                    "--epochs", args.feedback_epochs,
                    "--batch-size", args.feedback_batch_size,
                    "--lr", args.feedback_lr,
                    "--weight-decay", args.feedback_weight_decay,
                    "--replay-ratio", args.replay_ratio,
                    "--seed", args.seed + round_index,
                    "--device", args.device,
                    "--num-workers", args.num_workers,
                    "--variable-policy", resolved_variable_policy,
                    "--dropout", resolved_dropout,
                ]
                _run_module("eprover_experiment.feedback_train", train_args)
            else:
                print(f"[resume] using existing checkpoint {next_checkpoint}", flush=True)
            current_checkpoint = next_checkpoint

    atomic_write_json(
        {"status": "complete", "completed_rounds": args.rounds},
        work_dir / "run_status.json",
    )
    print(f"[done] results are under {work_dir}", flush=True)


if __name__ == "__main__":
    main()
