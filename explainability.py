import argparse
import json
import os
import tempfile
from pathlib import Path

os.environ["MPLCONFIGDIR"] = os.environ.get(
    "MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib_cache")
)
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from configs.config import BATCH_SIZE, DATASET_FOLD, MAGNIFICATION, NUM_WORKERS, PIN_MEMORY, SEED
from models.model import AdaptiveDINOv2KAN
from utils.dataset import get_breakhis_dataloaders
from utils.trainer import set_seed

ROOT_DIR = Path(__file__).resolve().parent
DATASET_DIR = ROOT_DIR / "dataset"
CSV_FILE = DATASET_DIR / "folds.csv"
OUTPUT_DIR = ROOT_DIR / "outputs" / "explainability"
DEFAULT_CHECKPOINT = (
    ROOT_DIR / "checkpoints" / "best_model.pth"
    if (ROOT_DIR / "checkpoints" / "best_model.pth").is_file()
    else ROOT_DIR / "checkpoints" / "smoke_test_best.pth"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Explainable AI Pipeline for Adaptive-DINOv2-KAN Histopathology Classification"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(DEFAULT_CHECKPOINT),
        help="Path to trained model checkpoint",
    )
    parser.add_argument("--fold", type=int, default=DATASET_FOLD, help="BreaKHis fold number")
    parser.add_argument("--mag", type=str, default=str(MAGNIFICATION), help="Magnification level")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed")

    return parser.parse_args()


def denormalize_image(tensor):
    """Convert normalized PyTorch image tensor [3, H, W] to uint8 RGB numpy array [H, W, 3]."""
    mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)

    img = tensor.cpu().numpy() * std + mean
    img = np.clip(img, 0.0, 1.0)
    img = (img.transpose(1, 2, 0) * 255).astype(np.uint8)

    return img


def compute_spatial_saliency(patch_tokens, attention_weights):
    """
    Computes spatial saliency map by projecting channel attention weights onto DINOv2 patch tokens.
    Subtracts spatial mean across patch tokens to remove baseline background bias vector.

    Args:
        patch_tokens: Tensor of shape (1, 256, 768) corresponding to 16x16 spatial patches.
        attention_weights: Tensor of shape (1, 768) soft feature attention weights.

    Returns:
        saliency_map: 2D numpy array of shape (224, 224) normalized in [0, 1].
    """
    # Demean across spatial dimension to remove constant DINOv2 background token bias
    patch_mean = patch_tokens.mean(dim=1, keepdim=True)
    patch_centered = patch_tokens - patch_mean

    weighted_patches = patch_centered * attention_weights.unsqueeze(1)
    spatial_scores = weighted_patches.sum(dim=-1).squeeze(0)  # (256,)
    grid_map = spatial_scores.reshape(16, 16).detach().cpu().numpy()
    grid_map = np.maximum(grid_map, 0)

    # Smooth spatial map to eliminate single-pixel boundary artifacts
    grid_map = cv2.GaussianBlur(grid_map, (3, 3), 0)
    saliency_map = cv2.resize(grid_map, (224, 224), interpolation=cv2.INTER_CUBIC)

    if saliency_map.max() > saliency_map.min():
        saliency_map = (saliency_map - saliency_map.min()) / (saliency_map.max() - saliency_map.min())
    else:
        saliency_map = np.zeros_like(saliency_map)

    return saliency_map


def overlay_heatmap(rgb_img, saliency_map, alpha=0.5):
    """Overlay jet heatmap onto RGB image."""
    heatmap = cv2.applyColorMap(np.uint8(255 * saliency_map), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(rgb_img, 1 - alpha, heatmap, alpha, 0)
    return overlay


def generate_sample_explanation(sample, model, device, save_path, category):
    """
    Generate 4-panel explanation figure for a selected image sample.
    Includes strict category assertion to prevent label/prediction mismatches.
    """
    img_tensor = sample["image"].unsqueeze(0).to(device)
    true_label = sample["label"]
    image_path = sample["path"]

    # Forward pass
    with torch.no_grad():
        details = model(img_tensor, return_details=True)
        _, patch_tokens = model.feature_extractor(img_tensor, return_patch_tokens=True)

    logits = details["logits"]
    probs = torch.softmax(logits, dim=1)[0]
    pred_label = torch.argmax(logits, dim=1).item()

    # STRICT ASSERTIONS BEFORE GENERATING VISUALIZATION
    if category == "TN":
        assert true_label == 0, f"TN assertion error: true_label must be 0 (Benign), got {true_label}"
        assert pred_label == 0, f"TN assertion error: pred_label must be 0 (Benign), got {pred_label}"
    elif category == "TP":
        assert true_label == 1, f"TP assertion error: true_label must be 1 (Malignant), got {true_label}"
        assert pred_label == 1, f"TP assertion error: pred_label must be 1 (Malignant), got {pred_label}"
    elif category == "FP":
        assert true_label == 0, f"FP assertion error: true_label must be 0 (Benign), got {true_label}"
        assert pred_label == 1, f"FP assertion error: pred_label must be 1 (Malignant), got {pred_label}"
    elif category == "FN":
        assert true_label == 1, f"FN assertion error: true_label must be 1 (Malignant), got {true_label}"
        assert pred_label == 0, f"FN assertion error: pred_label must be 0 (Benign), got {pred_label}"

    true_str = "Malignant" if true_label == 1 else "Benign"
    pred_str = "Malignant" if pred_label == 1 else "Benign"
    confidence = probs[pred_label].item()

    att_weights = details["attention_weights"]  # (1, 768)

    # Compute saliency map and overlay
    rgb_img = denormalize_image(sample["image"])
    saliency_map = compute_spatial_saliency(patch_tokens, att_weights)
    heatmap_overlay = overlay_heatmap(rgb_img, saliency_map)

    # Top-15 attention weights
    top_indices = torch.topk(att_weights[0], k=15).indices.cpu().numpy()
    top_values = att_weights[0][top_indices].cpu().numpy()

    # Plot 4 panels
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))

    # Panel 1: Original RGB + Prediction Metadata
    axes[0].imshow(rgb_img)
    axes[0].set_title(f"True: {true_str}\nPred: {pred_str} ({confidence*100:.1f}%)")
    axes[0].axis("off")

    # Panel 2: Channel Attention Weights (Top-15)
    axes[1].barh(range(15), top_values[::-1], color="teal")
    axes[1].set_yticks(range(15))
    axes[1].set_yticklabels([f"Ch {idx}" for idx in top_indices[::-1]])
    axes[1].set_xlabel("Attention Weight")
    axes[1].set_title("Top-15 Channel Attention")
    axes[1].grid(True, linestyle=":", alpha=0.5)

    # Panel 3: Heatmap Overlay on RGB
    axes[2].imshow(heatmap_overlay)
    axes[2].set_title("Spatial Saliency Overlay")
    axes[2].axis("off")

    # Panel 4: Heatmap Only
    im4 = axes[3].imshow(saliency_map, cmap="jet")
    axes[3].set_title("Attention Heatmap")
    axes[3].axis("off")
    fig.colorbar(im4, ax=axes[3], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)

    log_msg = (
        f"Category: {category:<3} | Image: {image_path}\n"
        f"  True Label: {true_str:<9} | Predicted Label: {pred_str:<9} | "
        f"Probability: {confidence*100:.2f}% | Output: {save_path.name}"
    )
    print(log_msg)

    return {
        "category": category,
        "image_path": str(image_path),
        "true_label": true_str,
        "predicted_label": pred_str,
        "confidence": float(confidence),
        "correct": bool(true_label == pred_label),
        "save_path": str(save_path),
    }


def run_explainability_pipeline(args):
    set_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Running Explainable AI (XAI) Pipeline")
    print(f"Device: {device} | Checkpoint: {args.checkpoint}")
    print("=" * 70)

    # 1. Load Test DataLoader
    _, _, test_loader = get_breakhis_dataloaders(
        csv_file=CSV_FILE,
        root_dir=DATASET_DIR,
        fold=args.fold,
        magnification=None if args.mag == "all" else args.mag,
        batch_size=1,
        num_workers=NUM_WORKERS,
        seed=args.seed,
        pin_memory=PIN_MEMORY,
    )

    # 2. Instantiate Model and Load Checkpoint
    model = AdaptiveDINOv2KAN(freeze_backbone=True).to(device)
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint '{checkpoint_path}' not found.")

    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    # 3. Select 1 example for each quadrant: TN, TP, FP, FN
    quadrants_needed = {"TN": None, "TP": None, "FP": None, "FN": None}

    for idx, (images, labels) in enumerate(test_loader):
        img_tensor = images.to(device)
        true_label = labels.item()

        with torch.no_grad():
            logits = model(img_tensor)
            pred_label = torch.argmax(logits, dim=1).item()

        rel_path = test_loader.dataset.data.iloc[idx]["filename"]

        if true_label == 0 and pred_label == 0 and quadrants_needed["TN"] is None:
            quadrants_needed["TN"] = {"image": images[0], "label": 0, "path": rel_path}
        elif true_label == 1 and pred_label == 1 and quadrants_needed["TP"] is None:
            quadrants_needed["TP"] = {"image": images[0], "label": 1, "path": rel_path}
        elif true_label == 0 and pred_label == 1 and quadrants_needed["FP"] is None:
            quadrants_needed["FP"] = {"image": images[0], "label": 0, "path": rel_path}
        elif true_label == 1 and pred_label == 0 and quadrants_needed["FN"] is None:
            quadrants_needed["FN"] = {"image": images[0], "label": 1, "path": rel_path}

        if all(val is not None for val in quadrants_needed.values()):
            break

    # Check that all 4 categories were found
    missing = [q for q, val in quadrants_needed.items() if val is None]
    if missing:
        raise RuntimeError(
            f"Failed to find test samples for categories: {missing}. "
            f"Please verify model checkpoint predictions across test set."
        )

    # Check that all 4 selected paths are unique
    selected_paths = [sample["path"] for sample in quadrants_needed.values()]
    assert len(set(selected_paths)) == 4, (
        f"Selected samples must be unique across all 4 categories. Got: {selected_paths}"
    )

    # 4. Generate Explanations for Selected Samples
    filenames = {
        "TN": "sample_tn_benign.png",
        "TP": "sample_tp_malignant.png",
        "FP": "sample_fp_benign_as_malignant.png",
        "FN": "sample_fn_malignant_as_benign.png",
    }

    report = {}

    print("Generating and verifying 4-panel XAI saliency plots...")
    for category, sample in quadrants_needed.items():
        save_path = OUTPUT_DIR / filenames[category]
        sample_meta = generate_sample_explanation(sample, model, device, save_path, category)
        report[category] = sample_meta

    # Save XAI Summary JSON
    json_path = OUTPUT_DIR / "explainability_report.json"
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    print("=" * 70)
    print(f"Explainability Visualizations Saved : {OUTPUT_DIR}")
    print(f"Explainability Report Saved          : {json_path}")
    print("=" * 70)

    return report


if __name__ == "__main__":
    args = parse_args()
    run_explainability_pipeline(args)
