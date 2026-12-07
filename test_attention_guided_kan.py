import unittest
import torch

from models.attention_guided_kan import AttentionGate, AttentionGuidedKAN


class TestAttentionGuidedKAN(unittest.TestCase):

    def setUp(self):
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.model = AttentionGuidedKAN(
            input_dim=768,
            hidden_dim=256,
            num_classes=2,
            num_knots=16,
        ).to(self.device)

    def test_attention_gate_shapes_and_weights(self):
        """1. Verify AttentionGate input, attention weight, and weighted feature shapes."""
        gate = AttentionGate(feature_dim=768, use_residual=True).to(self.device)
        dummy_input = torch.randn(16, 768, device=self.device)

        weighted, att_weights = gate(dummy_input)

        self.assertEqual(dummy_input.shape, torch.Size([16, 768]))
        self.assertEqual(att_weights.shape, torch.Size([16, 768]))
        self.assertEqual(weighted.shape, torch.Size([16, 768]))

        # Softmax / Sigmoid bounds [0, 1]
        self.assertTrue((att_weights >= 0.0).all().item())
        self.assertTrue((att_weights <= 1.0).all().item())

    def test_forward_pass_batch_1(self):
        """2. Test AttentionGuidedKAN forward pass with batch size 1."""
        dummy_input = torch.randn(1, 768, device=self.device)
        logits, att_weights = self.model(dummy_input)

        self.assertEqual(logits.shape, torch.Size([1, 2]))
        self.assertEqual(att_weights.shape, torch.Size([1, 768]))
        self.assertFalse(torch.isnan(logits).any().item())
        self.assertFalse(torch.isinf(logits).any().item())

    def test_forward_pass_batch_16(self):
        """3. Test AttentionGuidedKAN forward pass with batch size 16."""
        dummy_input = torch.randn(16, 768, device=self.device)
        logits, att_weights = self.model(dummy_input)

        self.assertEqual(logits.shape, torch.Size([16, 2]))
        self.assertEqual(att_weights.shape, torch.Size([16, 768]))
        self.assertFalse(torch.isnan(logits).any().item())
        self.assertFalse(torch.isinf(logits).any().item())

    def test_attention_influences_kan_input(self):
        """4. Verify that attention weights actively modify features passed into KAN."""
        dummy_input = torch.randn(4, 768, device=self.device)
        weighted, att_weights = self.model.attention_gate(dummy_input)

        # Confirm weighted features differ from raw unweighted input
        self.assertFalse(
            torch.allclose(weighted, dummy_input, atol=1e-3),
            "Attention mechanism must actively modify the features passed to KAN."
        )

    def test_end_to_end_gradient_propagation(self):
        """5. Confirm gradients propagate through AttentionGate, KAN1, and KAN2."""
        dummy_input = torch.randn(4, 768, device=self.device, requires_grad=True)
        logits, _ = self.model(dummy_input)

        loss = logits.sum()
        loss.backward()

        self.assertIsNotNone(dummy_input.grad)
        self.assertGreater(dummy_input.grad.abs().sum().item(), 0.0)

        # Attention gate parameter gradients
        for param in self.model.attention_gate.parameters():
            self.assertIsNotNone(param.grad)
            self.assertGreater(param.grad.abs().sum().item(), 0.0)

        # KAN 1 parameter gradients
        self.assertIsNotNone(self.model.kan1.coefficients.grad)
        self.assertGreater(self.model.kan1.coefficients.grad.abs().sum().item(), 0.0)

        # KAN 2 parameter gradients
        self.assertIsNotNone(self.model.kan2.coefficients.grad)
        self.assertGreater(self.model.kan2.coefficients.grad.abs().sum().item(), 0.0)

    def test_invalid_input_dimension(self):
        """6. Test invalid input shapes raise ValueError."""
        invalid_input = torch.randn(16, 512, device=self.device)
        with self.assertRaises(ValueError):
            self.model(invalid_input)


if __name__ == "__main__":
    unittest.main()