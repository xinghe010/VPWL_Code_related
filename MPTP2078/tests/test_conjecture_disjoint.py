import json
import os
import pickle
import tempfile
import unittest
from pathlib import Path

from lpwl_v72.protocol import audit_data, enforce_audit, load_pairs, resolve_split_file
from tools.build_conjecture_disjoint import build_split


class ConjectureDisjointSplitTest(unittest.TestCase):
    def _make_source(self, root):
        source = Path(root) / "source"
        groups = {
            f"c{index}": [
                [f"c{index}", f"p{index}_positive", 1],
                [f"c{index}", f"p{index}_negative", 0],
            ]
            for index in range(1, 9)
        }
        assignments = {
            "train": ["c1", "c3", "c5"],
            "valid": ["c2", "c6"],
            "test": ["c4", "c7", "c8"],
        }
        for split, names in assignments.items():
            path = source / split / "raw" / f"{split}.json"
            path.parent.mkdir(parents=True)
            with path.open("w", encoding="utf-8") as handle:
                for name in names:
                    for row in groups[name]:
                        handle.write(json.dumps(row) + "\n")
        (source / "statements").write_text(
            "fof(c1,conjecture,p(a)).\n", encoding="utf-8"
        )
        with (source / "node_dict.pkl").open("wb") as handle:
            pickle.dump({"UNK": 0, "p": 1, "VAR": 2}, handle)
        atp = Path(root) / "atp.json"
        atp.write_text(json.dumps(["c7", "c8"]), encoding="utf-8")
        return source, atp

    def test_deterministic_grouped_split_and_strict_audit(self):
        with tempfile.TemporaryDirectory() as root:
            source, atp = self._make_source(root)
            output = Path(root) / "grouped"
            first = build_split(
                source,
                output,
                atp,
                valid_fraction=0.25,
                seed=42,
                search_trials=64,
            )
            second = build_split(
                source,
                output,
                atp,
                valid_fraction=0.25,
                seed=42,
                search_trials=64,
            )
            self.assertEqual(first, second)
            audit = audit_data(output, profile="conjecture_disjoint")
            enforce_audit(audit)
            self.assertTrue(audit["structural_match"])
            self.assertTrue(audit["checks"]["no_cross_split_conjecture_overlap"])
            self.assertEqual(set(first["split_conjectures"]["test"]), {"c7", "c8"})

            split_sets = {
                split: {
                    row[0]
                    for row in load_pairs(resolve_split_file(str(output), split))
                }
                for split in ("train", "valid", "test")
            }
            self.assertFalse(split_sets["train"] & split_sets["valid"])
            self.assertFalse(split_sets["train"] & split_sets["test"])
            self.assertFalse(split_sets["valid"] & split_sets["test"])

    def test_missing_atp_conjecture_fails(self):
        with tempfile.TemporaryDirectory() as root:
            source, atp = self._make_source(root)
            atp.write_text(json.dumps(["missing"]), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "no classification pairs"):
                build_split(source, Path(root) / "grouped", atp, search_trials=8)

    def test_manifest_tampering_fails_audit(self):
        with tempfile.TemporaryDirectory() as root:
            source, atp = self._make_source(root)
            output = Path(root) / "grouped"
            build_split(source, output, atp, search_trials=16)
            test_path = Path(resolve_split_file(str(output), "test"))
            with test_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(["c1", "p_tampered", 0]) + "\n")
            audit = audit_data(output, profile="conjecture_disjoint")
            self.assertFalse(audit["structural_match"])
            with self.assertRaises(RuntimeError):
                enforce_audit(audit)


if __name__ == "__main__":
    unittest.main()
