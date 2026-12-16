import importlib
import sys
import types
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PACKAGE = "deepmath_fol_witness"


class FakeTensor:
    def __init__(self, shape):
        self.shape = tuple(shape)

    def size(self, dim=None):
        return self.shape if dim is None else self.shape[dim]


class FakeData:
    def __init__(self, *args, **kwargs):
        pass

    def __inc__(self, key, value, *args, **kwargs):
        return 0


class FakeInMemoryDataset:
    pass


sys.modules["torch"] = types.SimpleNamespace(
    tensor=lambda value, dtype=None: value,
    long="long",
    float="float",
)
sys.modules["torch_geometric"] = types.SimpleNamespace()
sys.modules["torch_geometric.data"] = types.SimpleNamespace(
    Data=FakeData, InMemoryDataset=FakeInMemoryDataset
)
sys.modules[f"{PACKAGE}.formula_parser"] = types.SimpleNamespace(
    fof_formula_transformer=None
)
sys.modules[f"{PACKAGE}.graph"] = types.SimpleNamespace(
    Graph=None,
    NODE_KIND_VARIABLE=5,
    parent_edge_type=None,
)
sys.modules[f"{PACKAGE}.unification_feature"] = types.SimpleNamespace(
    REL_NAMES=(),
    SIM_RELATION_SET=frozenset(),
    STRICT_RELATION_SET=frozenset(),
    build_indexed_cross_graph_edges=None,
    build_exact_join_witness=None,
)
dataset_name = f"{PACKAGE}.dataset"
PairData = importlib.import_module(dataset_name).PairData
for module_name in [
    dataset_name,
    f"{PACKAGE}.formula_parser",
    f"{PACKAGE}.graph",
    f"{PACKAGE}.unification_feature",
    "torch_geometric.data",
    "torch_geometric",
    "torch",
]:
    sys.modules.pop(module_name, None)


class PairDataBatchingTest(unittest.TestCase):
    def test_join_and_edge_offsets(self):
        data = PairData(
            x_s=FakeTensor((5,)),
            x_t=FakeTensor((7,)),
            join_rel=FakeTensor((3,)),
            raw_example_id=[17],
        )
        self.assertEqual(data.__inc__("join_node_s", None), 5)
        self.assertEqual(data.__inc__("join_node_t", None), 7)
        self.assertEqual(data.__inc__("join_slot_s", None), 3)
        self.assertEqual(data.__inc__("join_slot_t", None), 3)
        self.assertEqual(data.__inc__("join_owner", None), 1)
        self.assertEqual(data.__inc__("raw_example_id", None), 0)
        self.assertEqual(
            data.__inc__("cross_edge_index", None), [[5], [7]]
        )


if __name__ == "__main__":
    unittest.main()
