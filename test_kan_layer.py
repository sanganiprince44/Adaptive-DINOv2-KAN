import unittest
import torch

from models.kan_layer import KANLayer


class TestKANLayer(unittest.TestCase):

    def setUp(self):
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.kan_layer = KANLayer(
            input_dim=768,
            output_dim=256,
            num_knots=16,
            degree=3,
        ).to(self.device)

    def test_kan_layer_batch_1(self):
        """1. Verify KANLayer forward pass with batch size 1."""
        dummy = torch.randn(1, 768, device=self.device)
        output = self.kan_layer(dummy)

        self.assertEqual(output.shape, torch.Size([1, 256]))
        self.assertFalse(torch.isnan(output).any().item())
        self.assertFalse(torch.isinf(output).any().item())

    def test_kan_layer_batch_16(self):
        """2. Verify KANLayer forward pass with batch size 16."""
        dummy = torch.randn(16, 768, device=self.device)
        output = self.kan_layer(dummy)

        self.assertEqual(output.shape, torch.Size([16, 256]))
        self.assertFalse(torch.isnan(output).any().item())
        self.assertFalse(torch.isinf(output).any().item())

    def test_kan_layer_gradient_flow(self):
        """3. Confirm backward pass computes non-zero gradients for coefficients and base_weight."""
        dummy = torch.randn(4, 768, device=self.device, requires_grad=True)
        output = self.kan_layer(dummy)
        loss = output.sum()
        loss.backward()

        self.assertIsNotNone(dummy.grad)
        self.assertGreater(dummy.grad.abs().sum().item(), 0.0)

        self.assertIsNotNone(self.kan_layer.coefficients.grad)
        self.assertGreater(self.kan_layer.coefficients.grad.abs().sum().item(), 0.0)

        self.assertIsNotNone(self.kan_layer.base_weight.grad)
        self.assertGreater(self.kan_layer.base_weight.grad.abs().sum().item(), 0.0)

    def test_parameter_count(self):
        """4. Verify parameter count calculation."""
        num_params = sum(p.numel() for p in self.kan_layer.parameters())

        # base_weight: 256*768 = 196,608
        # coefficients: 768*18*256 = 3,538,944
        # bias: 256
        # layer_norm weight + bias: 768 + 768 = 1,536
        expected_params = 196608 + 3538944 + 256 + 1536
        self.assertEqual(num_params, expected_params)


if __name__ == "__main__":
    unittest.main()