import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from deepmath_fol_witness.build_retrieval_candidates import (
    _build_retrieval_contract,
    _can_reuse_candidates,
)
from deepmath_fol_witness.fuse_rankings import _fusion_contract
from deepmath_fol_witness.provenance import (
    sha256_file,
    stable_json_sha256,
    write_json_atomic,
)
from deepmath_fol_witness.rerank_provenance import (
    build_rerank_contract,
    load_completed_partial,
)
from deepmath_fol_witness.tune_fusion import _tuning_contract


class ProvenanceContractTest(unittest.TestCase):
    def _file(self, directory, name, text):
        path = Path(directory) / name
        path.write_text(text, encoding="utf-8")
        return str(path)

    def test_retrieval_contract_binds_parameters_inputs_and_source(self):
        with tempfile.TemporaryDirectory() as directory:
            statements = self._file(directory, "statements", "fof(a,axiom,p(a)).\n")
            chronology = self._file(directory, "seq", "a\n")
            problems = self._file(directory, "problems.jsonl", "{}\n")
            split = self._file(directory, "split.json", "{}\n")
            source = self._file(directory, "source.py", "version = 1\n")
            kwargs = {
                "split": "test",
                "pool_size": 2048,
                "k1": 1.5,
                "b": 0.75,
                "availability_protocol": "chronological_prefix",
                "statements_path": statements,
                "chronology_path": chronology,
                "availability_path": "",
                "problems_path": problems,
                "split_manifest_path": split,
                "source_path": source,
            }
            contract = _build_retrieval_contract(**kwargs)
            changed_parameter = _build_retrieval_contract(**{**kwargs, "k1": 1.2})
            self.assertNotEqual(contract, changed_parameter)

            Path(statements).write_text("fof(a,axiom,q(a)).\n", encoding="utf-8")
            changed_input = _build_retrieval_contract(**kwargs)
            self.assertNotEqual(contract, changed_input)

    def test_candidate_reuse_requires_matching_output_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            candidate = self._file(directory, "candidates.jsonl", "{}\n")
            summary = str(Path(directory) / "summary.json")
            contract = {"schema_version": 1, "stage": "test"}
            write_json_atomic(
                {
                    "retrieval_contract": contract,
                    "retrieval_contract_sha256": stable_json_sha256(contract),
                    "candidate_sha256": sha256_file(candidate),
                },
                summary,
            )
            self.assertTrue(
                _can_reuse_candidates(candidate, summary, contract)
            )
            Path(candidate).write_text("{\"changed\": true}\n", encoding="utf-8")
            self.assertFalse(
                _can_reuse_candidates(candidate, summary, contract)
            )

    def test_rerank_contract_binds_checkpoint_and_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            data_root = Path(directory) / "data"
            data_root.mkdir()
            for name, text in (
                ("premises", "fof(p,axiom,p(a)).\n"),
                ("conjectures", "fof(c,axiom,p(a)).\n"),
                ("nodes.pkl", "nodes"),
            ):
                (data_root / name).write_text(text, encoding="utf-8")
            candidates = self._file(directory, "candidates.jsonl", "{}\n")
            checkpoint = self._file(directory, "model.pt", "model-v1")
            args = SimpleNamespace(
                data_root=str(data_root),
                statements_file="premises",
                conjecture_statements_file="conjectures",
                node_dict_file="nodes.pkl",
                candidates_jsonl=candidates,
                checkpoint=checkpoint,
                witness_backend="exact_join",
                disabled_relations=[],
                no_literal_pool=False,
                no_relation_attention=False,
                hidden=256,
                layers=3,
                type_dim=16,
                n_rules=8,
                device="cuda",
                batch_size=32,
                build_chunk=256,
            )
            contract = build_rerank_contract(args)
            Path(checkpoint).write_text("model-v2", encoding="utf-8")
            self.assertNotEqual(contract, build_rerank_contract(args))

    def test_partial_rerank_rejects_stale_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            partial = Path(directory) / "ranking.partial"
            partial.write_text(
                json.dumps(
                    {"problem": "p1", "rerank_contract_sha256": "current"}
                )
                + "\n",
                encoding="utf-8",
            )
            self.assertEqual(
                load_completed_partial(str(partial), "current"), {"p1"}
            )
            with self.assertRaisesRegex(ValueError, "stale contract"):
                load_completed_partial(str(partial), "different")

    def test_fusion_and_tuning_contracts_bind_their_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            rankings = self._file(directory, "rankings.jsonl", "{}\n")
            tuning = self._file(directory, "tuning.json", "{}\n")
            fusion = _fusion_contract(rankings, 0.4, tuning_json=tuning)
            tuned = _tuning_contract(rankings, [0.0, 0.5, 1.0], "mrr", 128)
            Path(rankings).write_text("{\"changed\": true}\n", encoding="utf-8")
            self.assertNotEqual(
                fusion, _fusion_contract(rankings, 0.4, tuning_json=tuning)
            )
            self.assertNotEqual(
                tuned,
                _tuning_contract(rankings, [0.0, 0.5, 1.0], "mrr", 128),
            )


if __name__ == "__main__":
    unittest.main()
