import unittest


try:
    from deepmath_fol_witness.verify_exact_join import verify
except (ImportError, OSError):
    verify = None


@unittest.skipIf(verify is None, "real torch/torch_scatter runtime is unavailable")
class JoinTensorNumericalTest(unittest.TestCase):
    def test_forward_and_backward_match_dense_reference(self):
        result = verify(trials=5, dim=8, tolerance=1e-5, device="cpu")
        self.assertTrue(result["passed"], msg=result)


if __name__ == "__main__":
    unittest.main()
