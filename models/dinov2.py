import torch
import torch.nn as nn
from transformers import AutoModel

from configs.config import MODEL_NAME, SELECTED_LAYERS


class DINOv2FeatureExtractor(nn.Module):
    """
    Multi-layer DINOv2 Feature Extractor for Histopathology Images.

    Extracts representations from layers 4, 8, and 12 of DINOv2 (facebook/dinov2-base):
    - Layer 4: Low-level micro-texture, staining gradients, and cell membrane boundaries.
    - Layer 8: Mid-level tissue histology, nuclear pleomorphism, and glandular architecture.
    - Layer 12: High-level semantic representation, global tumor context, and diagnostic features.
    """

    def __init__(
        self,
        model_name=MODEL_NAME,
        selected_layers=SELECTED_LAYERS,
        freeze=True,
    ):
        """
        Args:
            model_name: Hugging Face model identifier (default: "facebook/dinov2-base").
            selected_layers: List of layer indices to extract (default: [4, 8, 12]).
            freeze: If True, freezes backbone parameters (no gradient updates).
        """
        super().__init__()

        self.model_name = model_name
        self.selected_layers = list(selected_layers)
        self.freeze = freeze

        self.model = AutoModel.from_pretrained(model_name)

        if self.freeze:
            self.freeze_backbone()

    def freeze_backbone(self):
        """
        Freeze all parameters in the DINOv2 backbone (disables gradient computation).
        """
        for param in self.model.parameters():
            param.requires_grad = False
        self.freeze = True

    def unfreeze_backbone(self):
        """
        Unfreeze all parameters in the DINOv2 backbone for fine-tuning.
        """
        for param in self.model.parameters():
            param.requires_grad = True
        self.freeze = False

    def forward(self, images, return_patch_tokens=False):
        """
        Args:
            images: Image tensor of shape (B, 3, H, W).
            return_patch_tokens: If True, returns tuple (features, patch_tokens_l12).
        Returns:
            List of tensors [F4, F8, F12], each of shape (B, 768).
            If return_patch_tokens is True, returns tuple ([F4, F8, F12], patch_tokens [B, 256, 768]).
        """
        if images.dim() != 4 or images.shape[1] != 3:
            raise ValueError(
                f"Expected input image shape (B, 3, H, W), got {images.shape}"
            )

        outputs = self.model(pixel_values=images, output_hidden_states=True)
        hidden_states = outputs.hidden_states

        features = []
        for layer in self.selected_layers:
            # Extract CLS token from hidden states: shape (B, 768)
            cls_token = hidden_states[layer][:, 0]
            features.append(cls_token)

        if return_patch_tokens:
            # Extract patch tokens (excluding CLS token): shape (B, 256, 768)
            patch_tokens = hidden_states[self.selected_layers[-1]][:, 1:]
            return features, patch_tokens

        return features