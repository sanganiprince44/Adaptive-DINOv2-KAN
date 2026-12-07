import unittest
import torch

from models.fusion import AdaptiveMultiScaleFusion


class TestAdaptiveMultiScaleFusion(unittest.TestCase):

    def setUp(self):
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.fusion = AdaptiveMultiScaleFusion(feature_dim=768).to(self.device)

    def test_fusion_shape_batch_1(self):
        """1. Verify fusion shape for batch size 1."""
        f4 = torch.randn(1, 768, device=self.device)
        f8 = torch.randn(1, 768, device=self.device)
        f12 = torch.randn(1, 768, device=self.device)

        fused, weights = self.fusion([f4, f8, f12], return_weights=True)

        self.assertEqual(fused.shape, torch.Size([1, 768]))
        self.assertEqual(weights.shape, torch.Size([1, 3, 768]))

    def test_fusion_shape_batch_16(self):
        """2. Verify fusion shape for batch size 16."""
        f4 = torch.randn(16, 768, device=self.device)
        f8 = torch.randn(16, 768, device=self.device)
        f12 = torch.randn(16, 768, device=self.device)

        fused, weights = self.fusion([f4, f8, f12], return_weights=True)

        self.assertEqual(fused.shape, torch.Size([16, 768]))
        self.assertEqual(weights.shape, torch.Size([16, 3, 768]))

    def test_numerical_stability(self):
        """3. Check for absence of NaN and Inf in fused output and weights."""
        f4 = torch.randn(16, 768, device=self.device) * 10.0
        f8 = torch.randn(16, 768, device=self.device) * 10.0
        f12 = torch.randn(16, 768, device=self.device) * 10.0

        fused, weights = self.fusion([f4, f8, f12], return_weights=True)

        self.assertFalse(torch.isnan(fused).any().item(), "NaN detected in fused output.")
        self.assertFalse(torch.isinf(fused).any().item(), "Inf detected in fused output.")
        self.assertFalse(torch.isnan(weights).any().item(), "NaN detected in fusion weights.")
        self.assertFalse(torch.isinf(weights).any().item(), "Inf detected in fusion weights.")

    def test_softmax_weight_normalization(self):
        """4. Verify that alpha + beta + gamma = 1.0 for every channel."""
        f4 = torch.randn(8, 768, device=self.device)
        f8 = torch.randn(8, 768, device=self.device)
        f12 = torch.randn(8, 768, device=self.device)

        _, weights = self.fusion([f4, f8, f12], return_weights=True)

        # Sum along layer dimension (dim=1)
        weight_sum = weights.sum(dim=1)
        expected_ones = torch.ones_like(weight_sum)

        self.assertTrue(
            torch.allclose(weight_sum, expected_ones, atol=1e-5),
            "Fusion weights do not sum to 1.0 across layers."
        )

    def test_gradients_flow_to_fusion_parameters(self):
        """5. Confirm that backward pass computes gradients for fusion parameters."""
        f4 = torch.randn(4, 768, device=self.device, requires_grad=True)
        f8 = torch.randn(4, 768, device=self.device, requires_grad=True)
        f12 = torch.randn(4, 768, device=self.device, requires_grad=True)

        fused = self.fusion([f4, f8, f12])
        loss = fused.pow(2).sum()
        loss.backward()

        # Check input feature gradients
        self.assertIsNotNone(f4.grad)
        self.assertGreater(f4.grad.abs().sum().item(), 0.0)

        # Check fusion module parameter gradients
        has_param_grad = False
        for param in self.fusion.parameters():
            if param.grad is not None and param.grad.abs().sum().item() > 0:
                has_param_grad = True
                break

        self.assertTrue(has_param_grad, "Adaptive fusion parameters did not receive gradients.")

    def test_data_dependent_adaptivity(self):
        """6. Test that different input features produce different fused outputs and weights."""
        input_set_A = [
            torch.ones(2, 768, device=self.device) * 1.0,
            torch.ones(2, 768, device=self.device) * 2.0,
            torch.ones(2, 768, device=self.device) * 3.0,
        ]
        input_set_B = [
            torch.ones(2, 768, device=self.device) * 5.0,
            torch.ones(2, 768, device=self.device) * -1.0,
            torch.ones(2, 768, device=self.device) * 0.5,
        ]

        fused_A, weights_A = self.fusion(input_set_A, return_weights=True)
        fused_B, weights_B = self.fusion(input_set_B, return_weights=True)

        self.assertFalse(
            torch.allclose(fused_A, fused_B, atol=1e-3),
            "Different inputs should produce different fused outputs."
        )
        self.assertFalse(
            torch.allclose(weights_A, weights_B, atol=1e-3),
            "Different inputs should produce different adaptive fusion weights."
        )


if __name__ == "__main__":
    unittest.main()