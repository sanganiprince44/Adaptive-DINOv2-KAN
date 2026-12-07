import torch
import torch.nn as nn

from models.kan_layer import KANLayer


class AttentionGate(nn.Module):
    """
    Feature-wise Attention Generator Module.
    Computes soft channel attention weights to selectively highlight key features.

    Residual Formulation:
        Refined_Feature = Fused_Feature + Attention_Weights * Fused_Feature

    This residual formulation provides a direct gradient highway while dynamically
    amplifying salient channel features prior to KAN classification.
    """

    def __init__(self, feature_dim=768, reduction=4, use_residual=True):
        """
        Args:
            feature_dim: Feature channel dimension (default: 768).
            reduction: Bottleneck reduction ratio (default: 4).
            use_residual: If True, adds identity residual connection (x + att * x).
        """
        super().__init__()

        self.use_residual = use_residual
        hidden = max(16, feature_dim // reduction)

        self.attention = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, feature_dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        """
        Args:
            x: Input feature tensor of shape (B, feature_dim).
        Returns:
            weighted: Attention-refined feature tensor of shape (B, feature_dim).
            attention_weights: Soft attention weights in [0, 1] of shape (B, feature_dim).
        """
        attention_weights = self.attention(x)

        if self.use_residual:
            weighted = x + attention_weights * x
        else:
            weighted = x * attention_weights

        return weighted, attention_weights


class AttentionGuidedKAN(nn.Module):
    """
    Attention-Guided Kolmogorov-Arnold Network (Attention-Guided KAN) Classifier.

    Architecture Pipeline:
        Fused Multi-Scale Feature [B, 768]
                    ↓
        Attention Gate -> Attention Weights [B, 768]
                    ↓
        Attention-Weighted Refined Feature [B, 768]
                    ↓
        KAN Layer 1 (768 -> 256) [B, 256]
                    ↓
        KAN Layer 2 (256 -> 2) [B, 2]
                    ↓
        Binary Classification Logits [B, 2]

    Note: The attention mechanism directly refines the input features provided to the
    subsequent KAN layers. Both attention weights and KAN activations remain inspectable.
    """

    def __init__(
        self,
        input_dim=768,
        hidden_dim=256,
        num_classes=2,
        num_knots=16,
        use_residual=True,
    ):
        """
        Args:
            input_dim: Fused feature dimension (default: 768).
            hidden_dim: Hidden dimension of first KAN layer (default: 256).
            num_classes: Number of target classes (default: 2 for Benign / Malignant).
            num_knots: Number of grid knots for B-spline basis expansion (default: 16).
            use_residual: If True, uses residual attention refinement.
        """
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        # 1. Feature-wise Attention Gate
        self.attention_gate = AttentionGate(
            feature_dim=input_dim,
            use_residual=use_residual,
        )

        # 2. Kolmogorov-Arnold Network (KAN) Classifier Stack
        self.kan1 = KANLayer(
            input_dim=input_dim,
            output_dim=hidden_dim,
            num_knots=num_knots,
        )
        self.kan2 = KANLayer(
            input_dim=hidden_dim,
            output_dim=num_classes,
            num_knots=num_knots,
        )

    def forward(self, x):
        """
        Args:
            x: Fused multi-scale feature tensor of shape (B, input_dim).
        Returns:
            logits: Classification logits of shape (B, num_classes).
            attention_weights: Soft feature attention weights of shape (B, input_dim).
        """
        if x.dim() != 2 or x.shape[1] != self.input_dim:
            raise ValueError(f"Expected input shape (B, {self.input_dim}), got {x.shape}")

        # 1. Attention refinement
        weighted_features, attention_weights = self.attention_gate(x)

        # 2. First KAN Layer (Edge-wise B-spline non-linear mapping)
        h = self.kan1(weighted_features)

        # 3. Second KAN Layer (Classification mapping)
        logits = self.kan2(h)

        return logits, attention_weights