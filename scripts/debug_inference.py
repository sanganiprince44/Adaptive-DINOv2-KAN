import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# Add root directory to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.model import AdaptiveDINOv2KAN
from utils.transforms import val_transform

DEFAULT_CHECKPOINT = (
    ROOT_DIR / "checkpoints" / "best_model.pth"
    if (ROOT_DIR / "checkpoints" / "best_model.pth").is_file()
    else ROOT_DIR / "checkpoints" / "smoke_test_best.pth"
)


def debug_image_inference(image_path, checkpoint_path=None, device_str=None):
    img_path = Path(image_path)
    if not img_path.is_file():
        raise FileNotFoundError(f"Image file not found: '{image_path}'")

    chk_path = Path(checkpoint_path) if checkpoint_path else DEFAULT_CHECKPOINT
    if not chk_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: '{chk_path}'")

    if device_str is None:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    # 1. Image & True Label
    true_label_str = "Unknown"
    filename_lower = img_path.name.lower()
    if "benign" in filename_lower or "sob_b_" in filename_lower:
        true_label_str = "Benign (0)"
    elif "malignant" in filename_lower or "sob_m_" in filename_lower:
        true_label_str = "Malignant (1)"

    # 2. Load Model & Checkpoint
    model = AdaptiveDINOv2KAN(freeze_backbone=True).to(device)
    state = torch.load(chk_path, map_location=device)
    state_dict = state.get("model_state_dict", state)
    model.load_state_dict(state_dict)
    model.eval()

    # 3. Preprocessing
    pil_img = Image.open(img_path).convert("RGB")
    tensor_img = val_transform(pil_img).unsqueeze(0).to(device)

    # Preprocessing Stats
    img_min = tensor_img.min().item()
    img_max = tensor_img.max().item()
    img_mean = tensor_img.mean().item()
    img_std = tensor_img.std().item()

    # 4. Feature Extraction & Prediction
    with torch.no_grad():
        details = model(tensor_img, return_details=True)
        f4 = details["layer4_feature"]
        f8 = details["layer8_feature"]
        f12 = details["layer12_feature"]
        fused = details["fused_feature"]
        attn_weights = details["attention_weights"]
        attn_guided = details["attention_weighted_feature"]
        logits = details["logits"]
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = torch.argmax(logits, dim=1).item()

    pred_label_str = "Benign (0)" if pred_idx == 0 else "Malignant (1)"

    print("--------------------------------")
    print("IMAGE")
    print("--------------------------------")
    print(f"Path: {img_path}")
    print(f"True label (if available): {true_label_str}")
    print()
    print("--------------------------------")
    print("MODEL")
    print("--------------------------------")
    print(f"Checkpoint: {chk_path}")
    print(f"Checkpoint size: {chk_path.stat().st_size} bytes")
    print(f"Device: {device}")
    print()
    print("--------------------------------")
    print("PREPROCESSING")
    print("--------------------------------")
    print(f"Shape: {list(tensor_img.shape)}")
    print(f"Dtype: {tensor_img.dtype}")
    print(f"Min: {img_min:.4f} | Max: {img_max:.4f}")
    print(f"Mean: {img_mean:.4f}")
    print(f"Std: {img_std:.4f}")
    print()
    print("--------------------------------")
    print("FEATURES")
    print("--------------------------------")
    print(f"Layer 4: {list(f4.shape)}")
    print(f"Layer 8: {list(f8.shape)}")
    print(f"Layer 12: {list(f12.shape)}")
    print(f"Fused: {list(fused.shape)}")
    print(f"Attention: {list(attn_weights.shape)}")
    print(f"KAN input: {list(attn_guided.shape)}")
    print()
    print("--------------------------------")
    print("PREDICTION")
    print("--------------------------------")
    print(f"Raw logits: Benign={logits[0, 0].item():.4f}, Malignant={logits[0, 1].item():.4f}")
    print(f"P(Benign): {probs[0].item()*100:.2f}%")
    print(f"P(Malignant): {probs[1].item()*100:.2f}%")
    print(f"Predicted class: {pred_label_str}")
    print("--------------------------------")

    return {
        "true_label": true_label_str,
        "pred_label": pred_label_str,
        "logits": logits[0].cpu().tolist(),
        "probs": probs.cpu().tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Debug Inference Script")
    parser.add_argument("image_path", type=str, help="Path to histopathology image")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint file")
    parser.add_argument("--device", type=str, default=None, help="Device (cpu, mps)")
    args = parser.parse_args()

    debug_image_inference(args.image_path, args.checkpoint, args.device)
