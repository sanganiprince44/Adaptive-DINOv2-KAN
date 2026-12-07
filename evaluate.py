import argparse
import json
import os
import tempfile
from pathlib import Path

# Configure non-blocking matplotlib temp directory
os.environ["MPLCONFIGDIR"] = os.environ.get(
    "MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib_cache")
)
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve

from configs.config import BATCH_SIZE, DATASET_FOLD, MAGNIFICATION, NUM_WORKERS, PIN_MEMORY, SEED
from models.model import AdaptiveDINOv2KAN
from utils.dataset import get_breakhis_dataloaders
from utils.metrics import compute_metrics
from utils.trainer import ModelTrainer, set_seed

ROOT_DIR = Path(__file__).resolve().parent
DATASET_DIR = ROOT_DIR / "dataset"
CSV_FILE = DATASET_DIR / "folds.csv"
OUTPUT_DIR = ROOT_DIR / "outputs"


DEFAULT_CHECKPOINT = (
    ROOT_DIR / "checkpoints" / "best_model.pth"
    if (ROOT_DIR / "checkpoints" / "best_model.pth").is_file()
    else ROOT_DIR / "checkpoints" / "smoke_test_best.pth"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate Trained Adaptive-DINOv2-KAN Model on BreaKHis Test Split"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(DEFAULT_CHECKPOINT),
        help="Path to trained model checkpoint file",
    )
    parser.add_argument("--fold", type=int, default=DATASET_FOLD, help="BreaKHis fold number (1-5)")
    parser.add_argument("--mag", type=str, default=str(MAGNIFICATION), help="Magnification (all, 40, 100, 200, 400)")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size for evaluation")
    parser.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR), help="Directory to save plots & metrics")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed")

    return parser.parse_args()


def plot_confusion_matrix(cm, save_path):
    """Save confusion matrix plot as PNG."""
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=np.array(cm), display_labels=["Benign (0)", "Malignant (1)"])
    disp.plot(cmap=plt.cm.Blues, ax=ax, values_format="d")
    ax.set_title("BreaKHis Test Set Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_roc_curve(y_true, y_probs, roc_auc, save_path):
    """Save ROC curve plot as PNG."""
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC Curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("Receiver Operating Characteristic (ROC) Curve")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def evaluate_checkpoint(args):
    set_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mag_val = None if args.mag == "all" else (int(args.mag) if args.mag.isdigit() else args.mag)

    print("=" * 60)
    print(f"Evaluating Model Checkpoint: {args.checkpoint}")
    print(f"Device: {device} | Test Fold: {args.fold} | Magnification: {args.mag}")
    print("=" * 60)

    # 1. Load Test DataLoader exclusively
    _, _, test_loader = get_breakhis_dataloaders(
        csv_file=CSV_FILE,
        root_dir=DATASET_DIR,
        fold=args.fold,
        magnification=mag_val,
        batch_size=args.batch_size,
        num_workers=NUM_WORKERS,
        val_ratio=0.2,
        seed=args.seed,
        pin_memory=PIN_MEMORY,
    )

    test_ds = test_loader.dataset
    print(f"Official Test Set Images: {len(test_ds):5d} | Class Dist: {test_ds.get_class_distribution()}")
    print("=" * 60)

    # 2. Instantiate Model and Load Checkpoint
    model = AdaptiveDINOv2KAN(freeze_backbone=True).to(device)

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint file '{checkpoint_path}' not found.")

    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    print(f"Successfully loaded checkpoint from epoch {state.get('epoch', 'N/A')}.")

    # 3. Model Inference on Test Set
    model.eval()
    all_targets = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)

            # Convert logits to positive class (Malignant=1) probabilities via Softmax
            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = torch.argmax(logits, dim=1)

            all_targets.extend(labels.numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    # 4. Compute Comprehensive Metrics
    metrics = compute_metrics(all_targets, all_preds, all_probs)

    print("=" * 60)
    print("BreaKHis Final Test Set Evaluation Results:")
    print("=" * 60)
    print(f"  Accuracy           : {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"  Precision          : {metrics['precision']:.4f}")
    print(f"  Recall/Sensitivity : {metrics['recall']:.4f}")
    print(f"  Specificity        : {metrics['specificity']:.4f}")
    print(f"  F1-Score           : {metrics['f1_score']:.4f}")
    print(f"  Balanced Accuracy  : {metrics['balanced_accuracy']:.4f}")
    print(f"  ROC-AUC            : {metrics['roc_auc']:.4f}")
    print(f"  Confusion Matrix   : {metrics['confusion_matrix']}")
    print("=" * 60)

    # 5. Generate and Save Visualizations & JSON
    cm_path = out_dir / "confusion_matrix.png"
    roc_path = out_dir / "roc_curve.png"
    json_path = out_dir / "evaluation_metrics.json"

    plot_confusion_matrix(metrics["confusion_matrix"], cm_path)
    plot_roc_curve(all_targets, all_probs, metrics["roc_auc"], roc_path)

    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved Confusion Matrix Plot : {cm_path}")
    print(f"Saved ROC Curve Plot        : {roc_path}")
    print(f"Saved Evaluation JSON       : {json_path}")
    print("=" * 60)

    return metrics


if __name__ == "__main__":
    args = parse_args()
    evaluate_checkpoint(args)
