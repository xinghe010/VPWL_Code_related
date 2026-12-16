import unittest

from deepmath_fol_witness.audit_witness import _slot_edge_counts_by_relation
from deepmath_fol_witness.method_contract import (
    contract_payload,
    REL_EXACT,
    REL_SAME_SCOPE,
    REL_UNIFIABLE,
    RELATION_SPECS,
    SIM_RELATION_SET,
    STRICT_RELATION_SET,
    VARIANT_SPECS,
)


class MethodContractTest(unittest.TestCase):
    def test_relation_families_are_disjoint_and_complete(self):
        relation_ids = {int(item["id"]) for item in RELATION_SPECS}
        self.assertFalse(SIM_RELATION_SET & STRICT_RELATION_SET)
        self.assertEqual(
            relation_ids, SIM_RELATION_SET | STRICT_RELATION_SET
        )
        self.assertIn(REL_EXACT, SIM_RELATION_SET)
        self.assertIn(REL_SAME_SCOPE, SIM_RELATION_SET)
        self.assertIn(REL_UNIFIABLE, STRICT_RELATION_SET)

    def test_canonical_variant_matches_paper_pipeline(self):
        payload = contract_payload()
        self.assertEqual(payload["canonical_variant"], "formula_exact_join")
        self.assertNotIn("clause_lifting", payload["pipeline"])
        ours = VARIANT_SPECS["formula_exact_join"]
        self.assertEqual(ours["input_representation"], "original_fol")
        self.assertTrue(ours["strict_witnesses"])
        self.assertTrue(ours["similarity_relations"])
        self.assertEqual(
            ours["similarity_execution"], "exact_join_tensor"
        )
        self.assertTrue(ours["relation_attention"])
        self.assertTrue(ours["literal_pooling"])

    def test_slot_audit_attributes_edges_to_each_relation(self):
        counts = _slot_edge_counts_by_relation(
            [0, 0, 1],
            [0, 0, 0, 1, 1],
            [REL_EXACT, REL_SAME_SCOPE],
        )
        self.assertEqual(counts[REL_EXACT], 6)
        self.assertEqual(counts[REL_SAME_SCOPE], 2)


if __name__ == "__main__":
    unittest.main()
