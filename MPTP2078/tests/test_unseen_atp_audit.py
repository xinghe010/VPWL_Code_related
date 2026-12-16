import json
import tempfile
import unittest
from pathlib import Path

from tools.audit_unseen_atp import audit_unseen_atp


class UnseenAtpAuditTest(unittest.TestCase):
    def test_same_held_out_test_passes(self):
        with tempfile.TemporaryDirectory() as root_text:
            root = Path(root_text)
            data = root / "data"
            rows = {
                "train": [["c1", "p1", 1], ["c1", "p2", 0]],
                "valid": [["c2", "p1", 1], ["c2", "p2", 0]],
                "test": [["c3", "p1", 1], ["c3", "p2", 0]],
            }
            for split, values in rows.items():
                path = data / split / "raw" / f"{split}.json"
                path.parent.mkdir(parents=True)
                path.write_text(
                    "".join(json.dumps(value) + "\n" for value in values),
                    encoding="utf-8",
                )
            chainy = root / "chainy"
            chainy.mkdir()
            (chainy / "c3.p").write_text(
                "fof(p1,axiom,p(a)).\n"
                "fof(p2,axiom,q(a)).\n"
                "fof(c3,conjecture,p(a)).\n",
                encoding="utf-8",
            )
            problems = root / "problems.json"
            problems.write_text(json.dumps(["c3"]), encoding="utf-8")
            audit = audit_unseen_atp(data, chainy, problems)
            self.assertEqual(audit["status"], "ok")
            self.assertTrue(audit["zero_conjecture_overlap"])
            self.assertTrue(audit["all_labeled_premises_in_chainy_candidates"])

    def test_mismatched_atp_test_fails(self):
        with tempfile.TemporaryDirectory() as root_text:
            root = Path(root_text)
            data = root / "data"
            for split, conjecture in (("train", "c1"), ("valid", "c2"), ("test", "c3")):
                path = data / split / "raw" / f"{split}.json"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps([conjecture, "p1", 1]) + "\n")
            chainy = root / "chainy"
            chainy.mkdir()
            problems = root / "problems.json"
            problems.write_text(json.dumps(["c4"]), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "differ"):
                audit_unseen_atp(data, chainy, problems)


if __name__ == "__main__":
    unittest.main()
