import json
import os
import pickle
import tempfile
import unittest

from lpwl_v72.protocol import PROFILES, audit_data


class ProtocolTest(unittest.TestCase):
    def test_reported_atwgnns_sizes(self):
        profile = PROFILES["atwgnns_mptp"]
        self.assertEqual(profile["total_size"], 69054)
        self.assertEqual(
            sum(profile["split_sizes"].values()), profile["total_size"]
        )

    def test_custom_jsonl_audit(self):
        with tempfile.TemporaryDirectory() as root:
            examples = {
                "train": [["c1", "p1", 1], ["c1", "p2", 0]],
                "valid": [["c2", "p1", 0]],
                "test": [["c3", "p3", 1]],
            }
            for split, pairs in examples.items():
                raw = os.path.join(root, split, "raw")
                os.makedirs(raw)
                with open(
                    os.path.join(raw, f"{split}.json"), "w", encoding="utf-8"
                ) as handle:
                    for pair in pairs:
                        handle.write(json.dumps(pair) + "\n")
            with open(os.path.join(root, "statements"), "w", encoding="utf-8") as handle:
                handle.write("fof(c1,conjecture,p(a)).\n")
            with open(os.path.join(root, "node_dict.pkl"), "wb") as handle:
                pickle.dump({"UNK": 0, "p": 1}, handle)

            audit = audit_data(root, profile="custom")
            self.assertTrue(audit["structural_match"])
            self.assertFalse(audit["strict_atwgnns_comparable"])
            self.assertEqual(audit["total"]["count"], 4)
            self.assertEqual(
                audit["node_dict"]["historical_variable_policy"],
                "node_dict.get(node.name, 0)",
            )


if __name__ == "__main__":
    unittest.main()
