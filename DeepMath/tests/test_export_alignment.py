import importlib
import sys
import types
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PACKAGE = "deepmath_fol_witness"
MODULE_NAME = f"{PACKAGE}.export_rankings"

sys.modules["torch"] = types.ModuleType("torch")
sys.modules["torch_geometric"] = types.ModuleType("torch_geometric")
loader = types.ModuleType("torch_geometric.loader")
loader.DataLoader = object
sys.modules["torch_geometric.loader"] = loader
dataset = types.ModuleType(f"{PACKAGE}.dataset")
dataset.FormulaGraphDataset = object
model = types.ModuleType(f"{PACKAGE}.model")
model.PremiseSelectionModel = object
utils = types.ModuleType(f"{PACKAGE}.utils")
utils.Statements = object
utils.load_pickle = lambda path: None
sys.modules[f"{PACKAGE}.dataset"] = dataset
sys.modules[f"{PACKAGE}.model"] = model
sys.modules[f"{PACKAGE}.utils"] = utils

module = importlib.import_module(MODULE_NAME)
group_rankings = module.group_rankings
for module_name in [
    MODULE_NAME,
    f"{PACKAGE}.dataset",
    f"{PACKAGE}.model",
    f"{PACKAGE}.utils",
    "torch_geometric.loader",
    "torch_geometric",
    "torch",
]:
    sys.modules.pop(module_name, None)


class ExportAlignmentTest(unittest.TestCase):
    def setUp(self):
        self.examples = [
            {"problem": "q0", "conj_name": "q0", "prem_name": "p0", "label": 1},
            {"problem": "broken", "conj_name": "broken", "prem_name": "bad", "label": 1},
            {"problem": "q0", "conj_name": "q0", "prem_name": "p2", "label": 0},
        ]

    def test_raw_ids_preserve_alignment_after_middle_skip(self):
        grouped = group_rankings(
            self.examples, [0.9, 0.1], [1, 0], [0, 2]
        )
        self.assertEqual(
            [item["premise"] for item in grouped["q0"]], ["p0", "p2"]
        )
        self.assertNotIn("broken", grouped)

    def test_duplicate_ids_are_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "duplicate raw_example_id"):
            group_rankings(
                self.examples, [0.9, 0.1], [1, 0], [0, 0]
            )


if __name__ == "__main__":
    unittest.main()
