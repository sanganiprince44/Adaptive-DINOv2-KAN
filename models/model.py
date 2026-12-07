import torch
import torch.nn as nn

from configs.config import MODEL_NAME, NUM_CLASSES, SELECTED_LAYERS
from models.attention_guided_kan import AttentionGuidedKAN
from models.dinov2 import DINOv2FeatureExtractor
from models.fusion import AdaptiveMultiScaleFusion


class AdaptiveDINOv2KAN(nn.Module):
    """
    End-to-End Model:
    Adaptive Multi-Scale DINOv2 Feature Fusion with Attention-Guided
    Kolmogorov-Arnold Networks for Breast Histopathology Cancer Classification.

    Complete Architecture Pipeline:
        Histopathology Image [B, 3, 224, 224]
                ↓
        DINOv2 Feature Extractor (Layers 4, 8, 12) -> [B, 768] each
                ↓
        Adaptive Channel-wise Multi-Scale Fusion -> Fused Feature [B, 768] & Fusion Weights [B, 3, 768]
                ↓
        Attention Gate -> Attention-Weighted Feature [B, 768] & Attention Weights [B, 768]
                ↓
        KAN Layer 1 (768 -> 256) -> [B, 256]
                ↓
        KAN Layer 2 (256 -> 2) -> [B, 2]
                ↓
        Binary Classification Logits [B, 2] (Benign / Malignant)
    """

    def __init__(
        self,
        model_name=MODEL_NAME,
        selected_layers=SELECTED_LAYERS,
        feature_dim=768,
        hidden_dim=256,
        num_classes=NUM_CLASSES,
        num_knots=16,
        freeze_backbone=True,
    ):
        """
        Args:
            model_name: Hugging Face model identifier (default: "facebook/dinov2-base").
            selected_layers: List of layer indices (default: [4, 8, 12]).
            feature_dim: Feature dimension per layer (default: 768).
            hidden_dim: Hidden dimension for KAN classifier (default: 256).
            num_classes: Number of classification logits (default: 2).
            num_knots: Number of B-spline grid knots (default: 16).
            freeze_backbone: If True, freezes DINOv2 backbone parameters.
        """
        super().__init__()

        self.model_name = model_name
        self.selected_layers = list(selected_layers)
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        # 1. Multi-scale DINOv2 Feature Extractor
        self.feature_extractor = DINOv2FeatureExtractor(
            model_name=model_name,
            selected_layers=selected_layers,
            freeze=freeze_backbone,
        )

        # 2. Channel-wise Adaptive Multi-Scale Fusion
        self.fusion = AdaptiveMultiScaleFusion(feature_dim=feature_dim)

        # 3. Attention-Guided KAN Classifier
        self.classifier = AttentionGuidedKAN(
            input_dim=feature_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            num_knots=num_knots,
        )

    def freeze_backbone(self):
        """Freeze DINOv2 backbone parameters."""
        self.feature_extractor.freeze_backbone()

    def unfreeze_backbone(self):
        """Unfreeze DINOv2 backbone parameters for end-to-end fine-tuning."""
        self.feature_extractor.unfreeze_backbone()

    def forward(self, images, return_details=False):
        """
        Args:
            images: Input image tensor of shape (B, 3, H, W).
            return_details: If True, returns a dict containing all intermediate outputs.

        Returns:
            If return_details is False:
                logits: Tensor of shape (B, 2).
            If return_details is True:
                dict: {
                    'logits': [B, 2],
                    'layer4_feature': [B, 768],
                    'layer8_feature': [B, 768],
                    'layer12_feature': [B, 768],
                    'fused_feature': [B, 768],
                    'fusion_weights': [B, 3, 768],
                    'attention_weighted_feature': [B, 768],
                    'attention_weights': [B, 768]
                }
        """
        # Step 1: Multi-Scale Feature Extraction via DINOv2
        multi_scale_features = self.feature_extractor(images)
        f4, f8, f12 = multi_scale_features

        # Step 2: Adaptive Channel-Wise Fusion
        fused_feature, fusion_weights = self.fusion(multi_scale_features, return_weights=True)

        # Step 3: Attention-Guided KAN Classification
        weighted_features, attention_weights = self.classifier.attention_gate(fused_feature)
        h = self.classifier.kan1(weighted_features)
        logits = self.classifier.kan2(h)

        if return_details:
            return {
                "logits": logits,
                "layer4_feature": f4,
                "layer8_feature": f8,
                "layer12_feature": f12,
                "fused_feature": fused_feature,
                "fusion_weights": fusion_weights,
                "attention_weighted_feature": weighted_features,
                "attention_weights": attention_weights,
            }

        return logits
