import argparse
import os
import sys
import tempfile
from pathlib import Path

os.environ["MPLCONFIGDIR"] = os.environ.get(
    "MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib_cache")
)
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from explainability import compute_spatial_saliency, denormalize_image, overlay_heatmap
from models.model import AdaptiveDINOv2KAN
from utils.transforms import val_transform

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = (
    ROOT_DIR / "checkpoints" / "best_model.pth"
    if (ROOT_DIR / "checkpoints" / "best_model.pth").is_file()
    else ROOT_DIR / "checkpoints" / "smoke_test_best.pth"
)
DEFAULT_OUTPUT_DIR = ROOT_DIR / "outputs" / "inference"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Single-Image Histopathology Cancer Classification Inference CLI"
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to input histopathology image (.png, .jpg, .tiff)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(DEFAULT_CHECKPOINT),
        help="Path to trained model checkpoint (.pth)",
    )
    parser.add_argument(
        "--save-viz",
        action="store_true",
        help="Generate and save explanation visualization",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory to save visualization outputs",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device override (cpu, mps)",
    )

    return parser.parse_args()


def load_image(image_path):
    """Load and validate histopathology image file."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Error: Image file '{image_path}' does not exist.")

    try:
        pil_img = Image.open(path).convert("RGB")
    except Exception as e:
        raise ValueError(f"Error: Failed to load unreadable image file '{image_path}': {e}")

    return pil_img


def load_model(checkpoint_path, device):
    """Load model and state dict with error handling."""
    chk_path = Path(checkpoint_path)
    if not chk_path.is_file():
        raise FileNotFoundError(f"Error: Checkpoint file '{checkpoint_path}' does not exist.")

    model = AdaptiveDINOv2KAN(freeze_backbone=True).to(device)

    try:
        state = torch.load(chk_path, map_location=device)
        state_dict = state.get("model_state_dict", state)
        model.load_state_dict(state_dict)
    except Exception as e:
        raise RuntimeError(f"Error: Incompatible checkpoint format for '{checkpoint_path}': {e}")

    model.eval()
    return model


def run_inference(image_path, checkpoint_path, save_viz=False, output_dir=DEFAULT_OUTPUT_DIR, device=None):
    if device is None:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(device)

    # 1. Load Image
    pil_img = load_image(image_path)

    # 2. Apply Exact DINOv2 Evaluation Preprocessing
    img_tensor = val_transform(pil_img).unsqueeze(0).to(device)

    # 3. Load Model Checkpoint
    model = load_model(checkpoint_path, device)

    # 4. Perform Model Inference
    with torch.no_grad():
        details = model(img_tensor, return_details=True)
        _, patch_tokens = model.feature_extractor(img_tensor, return_patch_tokens=True)

    logits = details["logits"]
    probs = torch.softmax(logits, dim=1)[0]
    pred_class_id = torch.argmax(logits, dim=1).item()

    class_names = ["Benign", "Malignant"]
    predicted_class = class_names[pred_class_id]
    confidence = probs[pred_class_id].item() * 100.0

    print("=" * 50)
    print("HISTOPATHOLOGY CANCER CLASSIFICATION INFERENCE")
    print("=" * 50)
    print(f"Input Image      : {image_path}")
    print(f"Predicted Class  : {predicted_class}")
    print(f"Confidence       : {confidence:.2f}%")
    print(f"Probabilities    : Benign: {probs[0]*100:.2f}% | Malignant: {probs[1]*100:.2f}%")
    print("=" * 50)

    # 5. Optional Visualization Generation
    if save_viz:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        save_filename = out_dir / f"inference_{Path(image_path).stem}.png"

        att_weights = details["attention_weights"]
        rgb_img = denormalize_image(img_tensor[0])
        saliency_map = compute_spatial_saliency(patch_tokens, att_weights)
        heatmap_overlay = overlay_heatmap(rgb_img, saliency_map)

        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

        axes[0].imshow(rgb_img)
        axes[0].set_title(f"Input Image\nPred: {predicted_class} ({confidence:.1f}%)")
        axes[0].axis("off")

        axes[1].imshow(heatmap_overlay)
        axes[1].set_title("Spatial Saliency Overlay")
        axes[1].axis("off")

        im2 = axes[2].imshow(saliency_map, cmap="jet")
        axes[2].set_title("Attention Heatmap")
        axes[2].axis("off")
        fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

        plt.tight_layout()
        plt.savefig(save_filename, dpi=300)
        plt.close(fig)

        print(f"Visualization saved to: {save_filename}")

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "probabilities": {
            "Benign": float(probs[0].item()),
            "Malignant": float(probs[1].item()),
        },
    }


if __name__ == "__main__":
    args = parse_args()
    try:
        run_inference(
            image_path=args.image,
            checkpoint_path=args.checkpoint,
            save_viz=args.save_viz,
            output_dir=args.output_dir,
            device=args.device,
        )
    except Exception as e:
        print(f"Inference Error: {e}", file=sys.stderr)
        sys.exit(1)
