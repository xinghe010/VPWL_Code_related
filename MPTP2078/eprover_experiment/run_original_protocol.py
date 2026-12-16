import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

from lpwl_v72.utils import load_pickle

from .common import (
    atomic_write_json,
    hash_payload,
    load_json_or_jsonl,
    parse_k_values,
    sha256_file,
    verify_frozen_method,
)
from .evaluate import eprover_version
from .model_io import resolve_model_spec, select_validation_checkpoint
from .mptp import problem_corpus_sha256


def _run_module(module, args):
    command = [sys.executable, "-m", module, *(str(item) for item in args)]
    print("[cmd] " + " ".join(shlex.quote(str(item)) for item in command), flush=True)
    subprocess.run(command, check=True)


def _training_matches(path, summary_path, init_checkpoint, feedback_json, expected):
    path = Path(path)
    summary_path = Path(summary_path)
    if not path.is_file() or not summary_path.is_file():
        return False
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    actual = {
        "epochs": summary.get("epochs"),
        "batch_size": summary.get("batch_size"),
        "lr": summary.get("lr"),
        "weight_decay": summary.get("weight_decay"),
        "lr_step": summary.get("lr_step"),
        "lr_gamma": summary.get("lr_gamma"),
        "ranking_weight": summary.get("ranking_weight"),
        "ranking_margin": summary.get("ranking_margin"),
        "seed": summary.get("seed"),
        "reset_model": summary.get("init_mode") == "fresh random initialization",
    }
    return (
        summary.get("init_checkpoint_sha256") == sha256_file(init_checkpoint)
        and summary.get("feedback_json_sha256") == sha256_file(feedback_json)
        and summary.get("output_checkpoint_sha256") == sha256_file(path)
        and actual == expected
    )


def build_parser():
    parser = argparse.ArgumentParser(
        description="Run the original MPTP2078 cascade and ranking-feedback protocol."
    )
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--chainy-dir", required=True)
    parser.add_argument("--test-problems", required=True)
    parser.add_argument("--eprover-bin", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--binary-results-root", default=None)
    parser.add_argument("--bootstrap-feedback-json", default=None)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument(
        "--k-values", nargs="+", type=int, default=[32, 64, 128, 256, 512, 1024]
    )
    parser.add_argument("--rank-topk", type=int, default=1024)
    parser.add_argument("--rank-batch-size", type=int, default=64)
    parser.add_argument("--eval-time-limit", type=int, default=10)
    parser.add_argument("--eval-memory-limit", type=int, default=10000)
    parser.add_argument("--eval-workers", type=int, default=1)
    parser.add_argument("--strategy", choices=("satauto", "auto", "none"), default="satauto")
    parser.add_argument("--round1-epochs", type=int, default=100)
    parser.add_argument("--later-round-epochs", type=int, default=20)
    parser.add_argument("--feedback-batch-size", type=int, default=32)
    parser.add_argument("--feedback-lr", type=float, default=1e-3)
    parser.add_argument("--feedback-weight-decay", type=float, default=1e-4)
    parser.add_argument("--feedback-lr-step", type=int, default=50)
    parser.add_argument("--feedback-lr-gamma", type=float, default=0.5)
    parser.add_argument("--ranking-weight", type=float, default=0.2)
    parser.add_argument("--ranking-margin", type=float, default=0.2)
    parser.add_argument("--proof-positive-weight", type=float, default=2.0)
    parser.add_argument("--hard-negative-ratio", type=float, default=1.0)
    parser.add_argument("--hard-negative-topn", type=int, default=128)
    parser.add_argument(
        "--round1-init", choices=("scratch", "warm_start"), default="scratch"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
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
        raise ValueError("rank-topk must be at least the largest cascade K")
    if args.problem_limit is not None and args.bootstrap_feedback_json:
        raise RuntimeError(
            "artifact bootstrap is disabled for problem-limited smoke tests; "
            "omit --bootstrap-feedback-json"
        )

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
    if args.bootstrap_feedback_json and not Path(args.bootstrap_feedback_json).is_file():
        raise RuntimeError(
            f"bootstrap feedback not found: {args.bootstrap_feedback_json}"
        )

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
        protocol_problems = protocol_problems[: args.problem_limit]

    protocol = {
        "schema_version": 2,
        "protocol_name": "MPTP2078_original_cascade_ranking_feedback",
        "model": "current frozen lpwl_v72 core with ATP-oriented outer-loop training",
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
        "evaluation": "sequential first-success cascade",
        "rounds": args.rounds,
        "k_values": list(k_values),
        "rank_topk": args.rank_topk,
        "eval_time_limit": args.eval_time_limit,
        "eval_memory_limit": args.eval_memory_limit,
        "eval_workers": args.eval_workers,
        "strategy": args.strategy,
        "round1_epochs": args.round1_epochs,
        "later_round_epochs": args.later_round_epochs,
        "feedback_batch_size": args.feedback_batch_size,
        "feedback_lr": args.feedback_lr,
        "feedback_weight_decay": args.feedback_weight_decay,
        "feedback_lr_step": args.feedback_lr_step,
        "feedback_lr_gamma": args.feedback_lr_gamma,
        "ranking_weight": args.ranking_weight,
        "ranking_margin": args.ranking_margin,
        "proof_positive_weight": args.proof_positive_weight,
        "hard_negative_ratio": args.hard_negative_ratio,
        "hard_negative_topn": args.hard_negative_topn,
        "round1_init": args.round1_init,
        "seed": args.seed,
        "resolved_variable_policy": resolved_variable_policy,
        "resolved_dropout": resolved_dropout,
        "problem_limit": args.problem_limit,
        "bootstrap_feedback_json": (
            str(Path(args.bootstrap_feedback_json).resolve())
            if args.bootstrap_feedback_json
            else None
        ),
        "bootstrap_feedback_sha256": (
            sha256_file(args.bootstrap_feedback_json)
            if args.bootstrap_feedback_json
            else None
        ),
        "claim_boundary": (
            "Round 0 is feedback-free. Reported rounds 1..N use proof feedback "
            "from the fixed benchmark and are transductive."
        ),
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
            "completed_feedback_rounds": [],
            "note": "rounds 1..N are transductive benchmark-feedback rounds",
        },
        work_dir / "run_status.json",
    )

    def rank_and_evaluate(round_index, current_checkpoint):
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

        cascade_dir = round_dir / "cascade"
        cascade_args = [
            "--rankings", ranking_path,
            "--chainy-dir", args.chainy_dir,
            "--test-problems", args.test_problems,
            "--eprover-bin", args.eprover_bin,
            "--output-dir", cascade_dir,
            "--k-values", *k_values,
            "--time-limit", args.eval_time_limit,
            "--memory-limit", args.eval_memory_limit,
            "--strategy", args.strategy,
            "--workers", args.eval_workers,
            "--resume",
        ]
        if args.problem_limit is not None:
            cascade_args += ["--problem-limit", args.problem_limit]
        _run_module("eprover_experiment.cascade_evaluate", cascade_args)
        atomic_write_json(
            {
                "round": round_index,
                "checkpoint": str(Path(current_checkpoint).resolve()),
                "checkpoint_sha256": sha256_file(current_checkpoint),
                "ranking": str(ranking_path.resolve()),
                "ranking_sha256": sha256_file(ranking_path),
                "cascade_results": str(
                    (cascade_dir / "cascade_results.json").resolve()
                ),
                "cascade_summary": str(
                    (cascade_dir / "cascade_summary.json").resolve()
                ),
            },
            round_dir / "round_manifest.json",
        )

    def summarize():
        summary_args = [
            "--work-dir", work_dir,
            "--test-problems", args.test_problems,
            "--expected-rounds", args.rounds,
            "--k-values", *k_values,
        ]
        if args.problem_limit is not None:
            summary_args += ["--problem-limit", args.problem_limit]
        _run_module("eprover_experiment.cascade_summarize", summary_args)

    def build_feedback(target_round, source_rounds):
        feedback_path = work_dir / "feedback" / f"feedback_for_round_{target_round:02d}.json"
        feedback_args = [
            "--work-dir", work_dir,
            "--round-indices", *source_rounds,
            "--base-train-json", data_root / "train" / "raw" / "train.json",
            "--output-json", feedback_path,
            "--hard-negative-ratio", args.hard_negative_ratio,
            "--hard-negative-topn", args.hard_negative_topn,
            "--proof-positive-weight", args.proof_positive_weight,
        ]
        if args.bootstrap_feedback_json:
            feedback_args += ["--bootstrap-feedback-json", args.bootstrap_feedback_json]
        _run_module("eprover_experiment.cascade_feedback", feedback_args)
        return feedback_path

    def train_round(round_index, init_checkpoint, feedback_path, epochs, reset_model):
        train_dir = work_dir / f"round_{round_index:02d}" / "ranking_feedback_train"
        output_checkpoint = work_dir / "checkpoints" / f"round_{round_index:02d}.pt"
        expected = {
            "epochs": int(epochs),
            "batch_size": int(args.feedback_batch_size),
            "lr": float(args.feedback_lr),
            "weight_decay": float(args.feedback_weight_decay),
            "lr_step": int(args.feedback_lr_step),
            "lr_gamma": float(args.feedback_lr_gamma),
            "ranking_weight": float(args.ranking_weight),
            "ranking_margin": float(args.ranking_margin),
            "seed": int(args.seed),
            "reset_model": bool(reset_model),
        }
        summary_path = train_dir / "ranking_feedback_train_summary.json"
        if args.resume and _training_matches(
            output_checkpoint,
            summary_path,
            init_checkpoint,
            feedback_path,
            expected,
        ):
            print(f"[resume] using existing checkpoint {output_checkpoint}", flush=True)
            return output_checkpoint
        if output_checkpoint.exists() or summary_path.exists():
            raise RuntimeError(
                f"incomplete or mismatched training artifacts for round {round_index}; "
                "use a new work directory"
            )
        train_args = [
            "--init-checkpoint", init_checkpoint,
            "--data-root", args.data_root,
            "--chainy-dir", args.chainy_dir,
            "--test-problems", args.test_problems,
            "--feedback-json", feedback_path,
            "--output-checkpoint", output_checkpoint,
            "--output-dir", train_dir,
            "--cache-root", work_dir / "feedback_cache",
            "--epochs", epochs,
            "--batch-size", args.feedback_batch_size,
            "--lr", args.feedback_lr,
            "--weight-decay", args.feedback_weight_decay,
            "--lr-step", args.feedback_lr_step,
            "--lr-gamma", args.feedback_lr_gamma,
            "--ranking-weight", args.ranking_weight,
            "--ranking-margin", args.ranking_margin,
            "--seed", args.seed,
            "--device", args.device,
            "--num-workers", args.num_workers,
            "--variable-policy", resolved_variable_policy,
            "--dropout", resolved_dropout,
        ]
        if reset_model:
            train_args.append("--reset-model")
        _run_module("eprover_experiment.ranking_feedback_train", train_args)
        return output_checkpoint

    print("[round 0] feedback-free checkpoint evaluation", flush=True)
    rank_and_evaluate(0, checkpoint)
    summarize()

    initial_sources = [] if args.bootstrap_feedback_json else [0]
    feedback_path = build_feedback(1, initial_sources)
    current_checkpoint = train_round(
        1,
        checkpoint,
        feedback_path,
        args.round1_epochs,
        reset_model=args.round1_init == "scratch",
    )

    completed = []
    for round_index in range(1, args.rounds + 1):
        print(f"[feedback round {round_index}/{args.rounds}]", flush=True)
        rank_and_evaluate(round_index, current_checkpoint)
        completed.append(round_index)
        summarize()
        atomic_write_json(
            {
                "status": "running" if round_index < args.rounds else "complete",
                "completed_feedback_rounds": completed,
                "current_checkpoint": str(Path(current_checkpoint).resolve()),
            },
            work_dir / "run_status.json",
        )
        if round_index == args.rounds:
            break
        source_rounds = list(range(1, round_index + 1))
        if not args.bootstrap_feedback_json:
            source_rounds.insert(0, 0)
        feedback_path = build_feedback(round_index + 1, source_rounds)
        current_checkpoint = train_round(
            round_index + 1,
            current_checkpoint,
            feedback_path,
            args.later_round_epochs,
            reset_model=False,
        )

    print(f"[done] original protocol results are under {work_dir}", flush=True)


if __name__ == "__main__":
    main()
