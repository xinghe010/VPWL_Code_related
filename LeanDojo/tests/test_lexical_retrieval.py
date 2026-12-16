import unittest
from types import SimpleNamespace

from lean_witness_v1.io import Pos, Premise
from lean_witness_v1.prepare_end_to_end import LexicalIndex, build_group_rows, tokens


def premise(name, code):
    return Premise(
        path="Mathlib/Test.lean",
        full_name=name,
        start=Pos(1, 1),
        end=Pos(1, 2),
        code=code,
    )


class LexicalRetrievalTest(unittest.TestCase):
    def test_retrieval_respects_accessible_candidates(self):
        docs = [
            premise("Nat.add_zero", "theorem Nat.add_zero : n + 0 = n"),
            premise("Nat.mul_zero", "theorem Nat.mul_zero : n * 0 = 0"),
            premise("Hidden.add_zero", "theorem Hidden.add_zero : n + 0 = n"),
        ]
        query = "n : Nat \u22a2 n + 0 = n Nat.add_zero"
        index = LexicalIndex(
            SimpleNamespace(all_premises=docs),
            query_vocab=set(tokens(query)),
            max_df_ratio=1.0,
        )
        accessible = [index.doc_id(docs[0]), index.doc_id(docs[1])]
        for method in ("jaccard", "bm25", "hybrid"):
            ranked = index.retrieve(
                query,
                accessible,
                method,
                limit=2,
                query_file="Mathlib/Test.lean",
            )
            self.assertEqual(ranked[0][0], index.doc_id(docs[0]))
            self.assertNotIn(index.doc_id(docs[2]), [doc_id for doc_id, _ in ranked])

    def test_hard_train_injects_positive_but_eval_does_not(self):
        docs = [
            premise("Nat.add_zero", "theorem Nat.add_zero : n + 0 = n"),
            premise("Nat.mul_zero", "theorem Nat.mul_zero : n * 0 = 0"),
        ]
        query = "n : Nat \u22a2 n + 0 = n"
        index = LexicalIndex(
            SimpleNamespace(all_premises=docs),
            query_vocab=set(tokens(query)),
            max_df_ratio=1.0,
        )
        positive_name = next(
            name for name, doc_id in index.name_to_id.items() if doc_id == index.doc_id(docs[0])
        )
        source = [{
            "problem": "state_a",
            "state_name": "state_a",
            "prem_name": positive_name,
            "label": 1,
            "pair_weight": 2.0,
            "group_id": 7,
            "file_path": "Mathlib/Test.lean",
            "theorem_full_name": "Test.goal",
            "tactic_idx": 0,
        }]
        retrieved = [(index.doc_id(docs[1]), 1.0)]
        train_rows = build_group_rows(
            index,
            source,
            retrieved,
            "hybrid",
            split="train",
            train_negative_limit=1,
        )
        eval_rows = build_group_rows(
            index,
            source,
            retrieved,
            "hybrid",
            split="test",
            train_negative_limit=1,
        )
        self.assertEqual([row["label"] for row in train_rows], [1, 0])
        self.assertEqual([row["label"] for row in eval_rows], [0])


if __name__ == "__main__":
    unittest.main()
