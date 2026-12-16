import hashlib
import ast
import json
import os
import unittest


class FrozenContractTest(unittest.TestCase):
    def test_historical_method_files_are_unchanged(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(
            os.path.join(root, "FROZEN_METHOD_SHA256.json"),
            "r",
            encoding="utf-8",
        ) as handle:
            expected = json.load(handle)
        for name, expected_hash in expected.items():
            path = os.path.join(root, "lpwl_v72", name)
            with open(path, "rb") as handle:
                actual = hashlib.sha256(handle.read()).hexdigest()
            self.assertEqual(actual, expected_hash, name)

    def test_no_per_epoch_test_evaluation(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(
            os.path.join(root, "lpwl_v72", "trainer.py"),
            "r",
            encoding="utf-8",
        ) as handle:
            source = handle.read()
        tree = ast.parse(source)
        test_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_run"
            and node.args
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == "test_loader"
        ]
        self.assertEqual(len(test_calls), 1)
        self.assertNotIn('history = {"train": [], "valid": [], "test": []}', source)


if __name__ == "__main__":
    unittest.main()
