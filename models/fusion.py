import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    """
    Squeeze-and-Excitation (SE) style Channel Attention Module.
    Refines channel representations independently prior to multi-scale fusion.
    """

    def __init__(self, feature_dim=768, reduction=4):
        super().__init__()

        hidden_dim = max(16, feature_dim // reduction)

        self.attention = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, feature_dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        weights = self.attention(x)
        return x * weights


class AdaptiveMultiScaleFusion(nn.Module):
    """
    Channel-wise Adaptive Multi-Scale Feature Fusion.

    Computes dynamic, data-dependent channel-wise weights (alpha, beta, gamma)
    across DINOv2 representations (Layer 4, Layer 8, Layer 12):

        Fused = alpha * F4 + beta * F8 + gamma * F12

    where alpha + beta + gamma = 1.0 for each channel, enforced via Softmax.

    Note: DINOv2 serves as the static/fine-tunable feature extractor backbone,
    while AdaptiveMultiScaleFusion provides the adaptive multi-scale fusion component.
    """

    def __init__(self, feature_dim=768, reduction=4):
        """
        Args:
            feature_dim: Channel dimension of input features (default: 768).
            reduction: Bottleneck reduction ratio for the gating network.
        """
        super().__init__()

        self.feature_dim = feature_dim
        self.num_layers = 3

        # Channel attention refinement per layer
        self.layer4_attention = ChannelAttention(feature_dim, reduction=reduction)
        self.layer8_attention = ChannelAttention(feature_dim, reduction=reduction)
        self.layer12_attention = ChannelAttention(feature_dim, reduction=reduction)

        # Dynamic channel-wise adaptive gating network
        joint_dim = feature_dim * self.num_layers
        hidden_dim = max(32, joint_dim // reduction)

        self.gate = nn.Sequential(
            nn.Linear(joint_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, joint_dim),
        )

        self.softmax = nn.Softmax(dim=1)

    def forward(self, features, return_weights=False):
        """
        Args:
            features: List of feature tensors [F4, F8, F12], each of shape (B, 768).
            return_weights: If True, also returns the channel-wise fusion weights (B, 3, 768).

        Returns:
            fused: Fused feature tensor of shape (B, 768).
            (Optional) weights: Channel-wise fusion weights of shape (B, 3, 768).
        """
        if len(features) != 3:
            raise ValueError(f"Expected 3 feature tensors [F4, F8, F12], got {len(features)}.")

        f4, f8, f12 = features

        if f4.dim() != 2 or f4.shape[1] != self.feature_dim:
            raise ValueError(f"Expected feature shape (B, {self.feature_dim}), got {f4.shape}.")

        # 1. Channel-wise attention refinement
        f4_refined = self.layer4_attention(f4)
        f8_refined = self.layer8_attention(f8)
        f12_refined = self.layer12_attention(f12)

        # 2. Joint representation aggregation
        concat_features = torch.cat([f4_refined, f8_refined, f12_refined], dim=-1)

        # 3. Channel-wise adaptive gate computation
        batch_size = f4.shape[0]
        gate_logits = self.gate(concat_features).view(batch_size, self.num_layers, self.feature_dim)

        # 4. Softmax normalization across the 3 layers (ensures sum = 1.0 for each channel)
        weights = self.softmax(gate_logits)

        alpha = weights[:, 0, :]  # Layer 4 weights: (B, 768)
        beta = weights[:, 1, :]   # Layer 8 weights: (B, 768)
        gamma = weights[:, 2, :]  # Layer 12 weights: (B, 768)

        # 5. Adaptive weighted combination
        fused = alpha * f4_refined + beta * f8_refined + gamma * f12_refined

        if return_weights:
            return fused, weights

        return fused