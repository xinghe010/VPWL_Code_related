import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from torch_geometric.loader import DataLoader

from lpwl_v72.dataset import FormulaGraphDataset, PairData
from lpwl_v72.formula_parser import fof_formula_transformer
from lpwl_v72.graph import Graph
from lpwl_v72.unification_feature import build_cross_graph_edges
from lpwl_v72.utils import load_pickle

from .common import atomic_write_json, hash_payload, load_json_or_jsonl, sha256_file
from .model_io import build_model, resolve_model_spec
from .mptp import normalize_formula_role, parse_problem


class FormulaPairEncoder:
    def __init__(self, node_dict, variable_policy):
        self.node_dict = node_dict
        self.variable_policy = variable_policy
        self._adapter = SimpleNamespace(
            node_dict=node_dict,
            variable_policy=variable_policy,
        )
        self._cache = {}

    def _formula_graph(self, formula):
        cached = self._cache.get(formula)
        if cached is not None:
            return cached
        tree = fof_formula_transformer(normalize_formula_role(formula))
        graph = Graph(tree, rename=False).graph
        encoded = FormulaGraphDataset.encode(self._adapter, graph)
        self._cache[formula] = (graph, encoded)
        return graph, encoded

    def pair(self, conjecture_formula, premise_formula):
        conjecture_graph, conjecture = self._formula_graph(conjecture_formula)
        premise_graph, premise = self._formula_graph(premise_formula)
        cross_index, cross_type, cross_weight = build_cross_graph_edges(
            conjecture_graph, premise_graph
        )
        cx, ci, c_rt_tm, c_rt_mb, c_literal = conjecture
        px, pi, p_rt_tm, p_rt_mb, p_literal = premise
        return PairData(
            x_s=cx,
            term_walk_index_s=ci,
            rt_tm_s=c_rt_tm,
            rt_mb_s=c_rt_mb,
            x_t=px,
            term_walk_index_t=pi,
            rt_tm_t=p_rt_tm,
            rt_mb_t=p_rt_mb,
            cross_edge_index=cross_index,
            cross_edge_type=cross_type,
            cross_edge_weight=cross_weight,
            literal_mask_s=c_literal,
            literal_mask_t=p_literal,
            y=torch.tensor([0], dtype=torch.long),
        )


def _score_batch(model, pairs, batch_size, device):
    loader = DataLoader(
        pairs,
        batch_size=batch_size,
        shuffle=False,
        follow_batch=["x_s", "x_t"],
    )
    scores = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            model(batch)
            scores.extend(
                torch.softmax(model.last_logits, dim=1)[:, 1].cpu().tolist()
            )
    return scores


def score_problem(model, encoder, problem, batch_size, device):
    names = list(problem.axioms)
    scored = []
    for offset in range(0, len(names), batch_size):
        chunk_names = names[offset:offset + batch_size]
        pairs = [
            encoder.pair(problem.conjecture_formula, problem.axioms[name])
            for name in chunk_names
        ]
        chunk_scores = _score_batch(model, pairs, batch_size, device)
        scored.extend(zip(chunk_names, chunk_scores))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored


def export_rankings(
    *,
    checkpoint,
    data_root,
    chainy_dir,
    test_problems,
    output_json,
    topk=1024,
    batch_size=64,
    device="cuda",
    variable_policy="auto",
    dropout=None,
    problem_limit=None,
    allow_skips=False,
    resume=False,
    save_every=5,
):
    data_root = Path(data_root)
    output_json = Path(output_json)
    if save_every <= 0:
        raise ValueError("save_every must be positive")
    output_json.parent.mkdir(parents=True, exist_ok=True)
    node_dict = load_pickle(data_root / "node_dict.pkl")
    spec = resolve_model_spec(
        checkpoint,
        len(node_dict),
        variable_policy=variable_policy,
        dropout=dropout,
    )
    resolved_device = torch.device(device)
    model = build_model(spec, resolved_device)
    encoder = FormulaPairEncoder(node_dict, spec["config"]["variable_policy"])

    problems = load_json_or_jsonl(test_problems)
    if isinstance(problems, dict):
        problems = list(problems)
    if problem_limit is not None:
        problems = problems[:problem_limit]

    run_protocol = {
        "schema_version": 1,
        "checkpoint_sha256": spec["checkpoint_sha256"],
        "node_dict_sha256": sha256_file(data_root / "node_dict.pkl"),
        "test_problems_sha256": sha256_file(test_problems),
        "chainy_dir": str(Path(chainy_dir).resolve()),
        "topk": int(topk),
        "problem_limit": problem_limit,
        "variable_policy": spec["config"]["variable_policy"],
        "dropout": spec["config"]["dropout"],
    }
    run_protocol["protocol_sha256"] = hash_payload(run_protocol)
    run_manifest_path = output_json.with_suffix(".run.json")
    if run_manifest_path.is_file():
        previous = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        if previous.get("protocol_sha256") != run_protocol["protocol_sha256"]:
            raise RuntimeError(
                "existing ranking output belongs to a different checkpoint or protocol"
            )
    elif resume and output_json.is_file():
        metadata_path = output_json.with_suffix(".meta.json")
        if not metadata_path.is_file():
            raise RuntimeError(
                "cannot safely resume legacy partial rankings without a run manifest"
            )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            metadata.get("checkpoint_sha256") != spec["checkpoint_sha256"]
            or metadata.get("test_problems_sha256") != run_protocol["test_problems_sha256"]
            or int(metadata.get("topk", -1)) != int(topk)
        ):
            raise RuntimeError("legacy ranking metadata does not match this run")
    atomic_write_json(run_protocol, run_manifest_path)

    rankings = {}
    score_preview = {}
    if resume and output_json.is_file():
        rankings = json.loads(output_json.read_text(encoding="utf-8"))
        preview_path = output_json.with_suffix(".scores.json")
        if preview_path.is_file():
            score_preview = json.loads(preview_path.read_text(encoding="utf-8"))

    skipped = []
    started = time.time()
    for index, problem_name in enumerate(problems, start=1):
        if problem_name in rankings:
            print(
                f"[rank {index}/{len(problems)}] {problem_name}: resumed",
                flush=True,
            )
            continue
        try:
            problem = parse_problem(problem_name, chainy_dir)
            scored = score_problem(
                model, encoder, problem, batch_size=batch_size, device=resolved_device
            )
            rankings[problem_name] = [name for name, _ in scored[:topk]]
            score_preview[problem_name] = [
                {"premise": name, "score": score}
                for name, score in scored[: min(10, len(scored))]
            ]
            print(
                f"[rank {index}/{len(problems)}] {problem_name}: "
                f"candidates={len(scored)} top1={scored[0][0]} "
                f"score={scored[0][1]:.6f}",
                flush=True,
            )
        except Exception as error:
            skipped.append({"problem": problem_name, "error": repr(error)})
            print(
                f"[rank {index}/{len(problems)}] {problem_name}: ERROR {error}",
                flush=True,
            )
            if not allow_skips:
                atomic_write_json(rankings, output_json)
                atomic_write_json(skipped, output_json.with_suffix(".skipped.json"))
                raise
        if index % save_every == 0 or index == len(problems):
            atomic_write_json(rankings, output_json)
            atomic_write_json(score_preview, output_json.with_suffix(".scores.json"))

    missing = [name for name in problems if name not in rankings]
    if missing and not allow_skips:
        raise RuntimeError(f"rankings missing {len(missing)} test problems")
    metadata = {
        "checkpoint": spec["checkpoint"],
        "checkpoint_sha256": spec["checkpoint_sha256"],
        "checkpoint_summary": spec["summary_path"],
        "model_config": spec["config"],
        "representation": "current lpwl_v72 FOL graph and witness implementation",
        "topk": int(topk),
        "problems_requested": len(problems),
        "problems_ranked": len(rankings),
        "skipped_count": len(skipped),
        "test_problems_sha256": sha256_file(test_problems),
        "node_dict_sha256": sha256_file(data_root / "node_dict.pkl"),
        "elapsed_seconds": time.time() - started,
    }
    atomic_write_json(metadata, output_json.with_suffix(".meta.json"))
    atomic_write_json(skipped, output_json.with_suffix(".skipped.json"))
    return metadata


def build_parser():
    parser = argparse.ArgumentParser(
        description="Rank MPTP2078 chainy premises with the current LPWL checkpoint."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--chainy-dir", required=True)
    parser.add_argument("--test-problems", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--topk", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--variable-policy",
        choices=("auto", "legacy_index0", "shared_var_embedding"),
        default="auto",
    )
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--problem-limit", type=int, default=None)
    parser.add_argument("--allow-skips", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-every", type=int, default=5)
    return parser


def main():
    args = build_parser().parse_args()
    export_rankings(
        checkpoint=args.checkpoint,
        data_root=args.data_root,
        chainy_dir=args.chainy_dir,
        test_problems=args.test_problems,
        output_json=args.output_json,
        topk=args.topk,
        batch_size=args.batch_size,
        device=args.device,
        variable_policy=args.variable_policy,
        dropout=args.dropout,
        problem_limit=args.problem_limit,
        allow_skips=args.allow_skips,
        resume=args.resume,
        save_every=args.save_every,
    )


if __name__ == "__main__":
    main()
