import unittest
import torch
import torch.nn as nn
import torch.optim as optim

from models.model import AdaptiveDINOv2KAN


class TestAdaptiveDINOv2KANModel(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        cls.model_frozen = AdaptiveDINOv2KAN(freeze_backbone=True).to(cls.device)

    def test_forward_pass_batch_2(self):
        """1. Verify forward pass and output shapes for batch size 2."""
        dummy_input = torch.randn(2, 3, 224, 224, device=self.device)
        with torch.no_grad():
            logits = self.model_frozen(dummy_input)

        self.assertEqual(logits.shape, torch.Size([2, 2]))
        self.assertEqual(logits.dtype, torch.float32)
        self.assertFalse(torch.isnan(logits).any().item())
        self.assertFalse(torch.isinf(logits).any().item())

    def test_forward_pass_batch_16(self):
        """2. Verify forward pass and output shapes for batch size 16."""
        dummy_input = torch.randn(16, 3, 224, 224, device=self.device)
        with torch.no_grad():
            logits = self.model_frozen(dummy_input)

        self.assertEqual(logits.shape, torch.Size([16, 2]))
        self.assertEqual(logits.dtype, torch.float32)
        self.assertFalse(torch.isnan(logits).any().item())
        self.assertFalse(torch.isinf(logits).any().item())

    def test_inspectability_details(self):
        """3. Verify return_details=True exposes all intermediate features & weights."""
        dummy_input = torch.randn(2, 3, 224, 224, device=self.device)
        with torch.no_grad():
            details = self.model_frozen(dummy_input, return_details=True)

        self.assertIn("logits", details)
        self.assertIn("layer4_feature", details)
        self.assertIn("layer8_feature", details)
        self.assertIn("layer12_feature", details)
        self.assertIn("fused_feature", details)
        self.assertIn("fusion_weights", details)
        self.assertIn("attention_weighted_feature", details)
        self.assertIn("attention_weights", details)

        self.assertEqual(details["logits"].shape, torch.Size([2, 2]))
        self.assertEqual(details["layer4_feature"].shape, torch.Size([2, 768]))
        self.assertEqual(details["layer8_feature"].shape, torch.Size([2, 768]))
        self.assertEqual(details["layer12_feature"].shape, torch.Size([2, 768]))
        self.assertEqual(details["fused_feature"].shape, torch.Size([2, 768]))
        self.assertEqual(details["fusion_weights"].shape, torch.Size([2, 3, 768]))
        self.assertEqual(details["attention_weighted_feature"].shape, torch.Size([2, 768]))
        self.assertEqual(details["attention_weights"].shape, torch.Size([2, 768]))

    def test_training_step_frozen_backbone(self):
        """4. Verify loss, backward pass, and optimizer step with frozen backbone."""
        dummy_input = torch.randn(2, 3, 224, 224, device=self.device)
        targets = torch.tensor([0, 1], device=self.device)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, self.model_frozen.parameters()),
            lr=1e-4
        )

        optimizer.zero_grad()
        logits = self.model_frozen(dummy_input)
        loss = criterion(logits, targets)

        self.assertFalse(torch.isnan(loss).item())
        loss.backward()
        optimizer.step()

        # Verify fusion and KAN parameters received gradients
        self.assertIsNotNone(self.model_frozen.fusion.gate[0].weight.grad)
        self.assertGreater(self.model_frozen.fusion.gate[0].weight.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(self.model_frozen.classifier.kan1.coefficients.grad)
        self.assertGreater(self.model_frozen.classifier.kan1.coefficients.grad.abs().sum().item(), 0.0)

        # Verify backbone parameters did NOT receive gradients when frozen
        for param in self.model_frozen.feature_extractor.parameters():
            self.assertIsNone(param.grad)

    def test_training_step_unfrozen_backbone(self):
        """5. Verify end-to-end backpropagation when backbone is unfrozen."""
        model_trainable = AdaptiveDINOv2KAN(freeze_backbone=False).to(self.device)

        dummy_input = torch.randn(2, 3, 224, 224, device=self.device)
        targets = torch.tensor([1, 0], device=self.device)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model_trainable.parameters(), lr=1e-5)

        optimizer.zero_grad()
        logits = model_trainable(dummy_input)
        loss = criterion(logits, targets)

        self.assertFalse(torch.isnan(loss).item())
        loss.backward()
        optimizer.step()

        # Verify DINOv2 parameters received gradients
        has_backbone_grad = False
        for param in model_trainable.feature_extractor.parameters():
            if param.grad is not None and param.grad.abs().sum().item() > 0:
                has_backbone_grad = True
                break

        self.assertTrue(has_backbone_grad, "Backbone parameters must receive gradients when unfrozen.")

    def test_parameter_count(self):
        """6. Verify parameter counts for frozen and trainable configurations."""
        total_params = sum(p.numel() for p in self.model_frozen.parameters())
        trainable_params_frozen = sum(p.numel() for p in self.model_frozen.parameters() if p.requires_grad)

        # DINOv2 base: ~86.6M params. Fusion + Classifier: ~5.3M params. Total: ~91.9M.
        self.assertGreater(total_params, 90000000)
        self.assertLess(trainable_params_frozen, 10000000)


if __name__ == "__main__":
    unittest.main()
