import unittest
import torch

from models.dinov2 import DINOv2FeatureExtractor
from configs.config import SELECTED_LAYERS, MODEL_NAME


class TestDINOv2FeatureExtractor(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        cls.extractor = DINOv2FeatureExtractor(
            model_name=MODEL_NAME,
            selected_layers=SELECTED_LAYERS,
            freeze=True,
        ).to(cls.device)

    def test_forward_batch_size_1(self):
        """Test forward pass with batch size 1."""
        dummy_input = torch.randn(1, 3, 224, 224, device=self.device)
        with torch.no_grad():
            features = self.extractor(dummy_input)

        self.assertEqual(len(features), 3)
        for f in features:
            self.assertEqual(f.shape, torch.Size([1, 768]))
            self.assertFalse(torch.isnan(f).any().item())
            self.assertFalse(torch.isinf(f).any().item())

    def test_forward_batch_size_16(self):
        """Test forward pass with batch size 16."""
        dummy_input = torch.randn(16, 3, 224, 224, device=self.device)
        with torch.no_grad():
            features = self.extractor(dummy_input)

        self.assertEqual(len(features), 3)
        for f in features:
            self.assertEqual(f.shape, torch.Size([16, 768]))
            self.assertFalse(torch.isnan(f).any().item())
            self.assertFalse(torch.isinf(f).any().item())

    def test_frozen_backbone_gradient_behavior(self):
        """Test that frozen backbone does not require or accumulate gradients."""
        self.extractor.freeze_backbone()
        dummy_input = torch.randn(2, 3, 224, 224, device=self.device)

        # Check all parameters have requires_grad=False
        for name, param in self.extractor.named_parameters():
            self.assertFalse(
                param.requires_grad,
                f"Parameter {name} should have requires_grad=False when frozen."
            )

        features = self.extractor(dummy_input)
        loss = sum(f.sum() for f in features)

        # Confirm loss cannot trigger backward due to no grad requirements
        self.assertFalse(loss.requires_grad)

    def test_trainable_backbone_gradient_behavior(self):
        """Test that unfrozen backbone properly computes gradients."""
        trainable_extractor = DINOv2FeatureExtractor(
            model_name=MODEL_NAME,
            selected_layers=SELECTED_LAYERS,
            freeze=False,
        ).to(self.device)

        dummy_input = torch.randn(2, 3, 224, 224, device=self.device)
        features = trainable_extractor(dummy_input)
        loss = sum(f.sum() for f in features)

        self.assertTrue(loss.requires_grad)
        loss.backward()

        # Check that at least some parameters have non-zero gradients
        has_grad = False
        for param in trainable_extractor.parameters():
            if param.grad is not None and param.grad.abs().sum() > 0:
                has_grad = True
                break
        self.assertTrue(has_grad, "Backbone parameters should accumulate gradients when unfrozen.")

    def test_invalid_input_shape(self):
        """Test that invalid input tensor shapes raise ValueError."""
        invalid_input = torch.randn(16, 768, device=self.device)
        with self.assertRaises(ValueError):
            self.extractor(invalid_input)


if __name__ == "__main__":
    unittest.main()