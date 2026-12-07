import unittest
import torch

from models.bspline import BSplineBasis


class TestBSplineBasis(unittest.TestCase):

    def setUp(self):
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.basis = BSplineBasis(degree=3, num_knots=16, grid_min=-1.0, grid_max=1.0).to(self.device)

    def test_bspline_basis_shape_and_dtype(self):
        """Verify basis tensor shape (B, in_features, num_basis) and dtype."""
        dummy = torch.randn(16, 768, device=self.device)
        output = self.basis(dummy)

        self.assertEqual(output.shape, torch.Size([16, 768, 18]))
        self.assertEqual(output.dtype, torch.float32)

    def test_partition_of_unity(self):
        """Verify that B-spline basis functions sum to 1.0 within grid domain."""
        grid_inputs = torch.linspace(-0.9, 0.9, 50, device=self.device).unsqueeze(-1) # (50, 1)
        bases = self.basis(grid_inputs) # (50, 1, 18)
        basis_sums = bases.sum(dim=-1)

        expected_ones = torch.ones_like(basis_sums)
        self.assertTrue(
            torch.allclose(basis_sums, expected_ones, atol=1e-5),
            "B-spline basis functions should satisfy partition of unity (sum = 1.0)."
        )

    def test_numerical_stability(self):
        """Verify absence of NaN and Inf values for extreme inputs."""
        extreme_inputs = torch.tensor([[-100.0, 100.0, 0.0, -1.0, 1.0]], device=self.device)
        output = self.basis(extreme_inputs)

        self.assertFalse(torch.isnan(output).any().item())
        self.assertFalse(torch.isinf(output).any().item())


if __name__ == "__main__":
    unittest.main()