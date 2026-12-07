import argparse
import json
import os
import tempfile
from pathlib import Path

os.environ["MPLCONFIGDIR"] = os.environ.get(
    "MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib_cache")
)
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from configs.config import BATCH_SIZE, DATASET_FOLD, MAGNIFICATION, NUM_WORKERS, PIN_MEMORY, SEED
from models.attention_guided_kan import AttentionGate
from models.dinov2 import DINOv2FeatureExtractor
from models.fusion import AdaptiveMultiScaleFusion
from models.kan_layer import KANLayer
from models.model import AdaptiveDINOv2KAN
from utils.dataset import get_breakhis_dataloaders
from utils.metrics import compute_metrics
from utils.trainer import set_seed

ROOT_DIR = Path(__file__).resolve().parent
DATASET_DIR = ROOT_DIR / "dataset"
CSV_FILE = DATASET_DIR / "folds.csv"
OUTPUT_DIR = ROOT_DIR / "outputs"


# ============================================================
# Ablation Experiment Architectures A - E
# ============================================================

class ExpA_DINOv2_FinalLayer(nn.Module):
    """Experiment A: DINOv2 Final Layer (Layer 12) Only + KAN Classifier"""

    def __init__(self, feature_dim=768, hidden_dim=256, num_classes=2):
        super().__init__()
        self.feature_extractor = DINOv2FeatureExtractor(selected_layers=[12], freeze=True)
        self.kan1 = KANLayer(input_dim=feature_dim, output_dim=hidden_dim)
        self.kan2 = KANLayer(input_dim=hidden_dim, output_dim=num_classes)

    def forward(self, images):
        features = self.feature_extractor(images)
        f12 = features[0]
        h = self.kan1(f12)
        logits = self.kan2(h)
        return logits


class ExpB_SimpleFusion(nn.Module):
    """Experiment B: DINOv2 Layers 4/8/12 + Simple Mean Average Fusion + KAN Classifier"""

    def __init__(self, feature_dim=768, hidden_dim=256, num_classes=2):
        super().__init__()
        self.feature_extractor = DINOv2FeatureExtractor(selected_layers=[4, 8, 12], freeze=True)
        self.kan1 = KANLayer(input_dim=feature_dim, output_dim=hidden_dim)
        self.kan2 = KANLayer(input_dim=hidden_dim, output_dim=num_classes)

    def forward(self, images):
        f4, f8, f12 = self.feature_extractor(images)
        fused = (f4 + f8 + f12) / 3.0
        h = self.kan1(fused)
        logits = self.kan2(h)
        return logits


class ExpC_AdaptiveFusion_Base(nn.Module):
    """Experiment C: DINOv2 Layers 4/8/12 + Adaptive Fusion + Linear Classifier"""

    def __init__(self, feature_dim=768, num_classes=2):
        super().__init__()
        self.feature_extractor = DINOv2FeatureExtractor(selected_layers=[4, 8, 12], freeze=True)
        self.fusion = AdaptiveMultiScaleFusion(feature_dim=feature_dim)
        self.head = nn.Linear(feature_dim, num_classes)

    def forward(self, images):
        features = self.feature_extractor(images)
        fused = self.fusion(features)
        logits = self.head(fused)
        return logits


class ExpD_AdaptiveFusion_KAN(nn.Module):
    """Experiment D: Layers 4/8/12 + Adaptive Fusion + KAN Classifier (No Attention)"""

    def __init__(self, feature_dim=768, hidden_dim=256, num_classes=2):
        super().__init__()
        self.feature_extractor = DINOv2FeatureExtractor(selected_layers=[4, 8, 12], freeze=True)
        self.fusion = AdaptiveMultiScaleFusion(feature_dim=feature_dim)
        self.kan1 = KANLayer(input_dim=feature_dim, output_dim=hidden_dim)
        self.kan2 = KANLayer(input_dim=hidden_dim, output_dim=num_classes)

    def forward(self, images):
        features = self.feature_extractor(images)
        fused = self.fusion(features)
        h = self.kan1(fused)
        logits = self.kan2(h)
        return logits


class ExpE_FullProposed(nn.Module):
    """Experiment E: Adaptive Fusion + Attention + KAN Classifier (Full Proposed Architecture)"""

    def __init__(self):
        super().__init__()
        self.model = AdaptiveDINOv2KAN(freeze_backbone=True)

    def forward(self, images):
        return self.model(images)


# ============================================================
# Evaluation & Benchmarking Engine
# ============================================================

def evaluate_ablation_model(model, dataloader, device):
    """Evaluates a single ablation model variant on the test dataset."""
    model.eval()
    all_targets = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = torch.argmax(logits, dim=1)

            all_targets.extend(labels.numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    return compute_metrics(all_targets, all_preds, all_probs)


def plot_ablation_comparison(ablation_results, save_path):
    """Generates comparison bar chart plot across Ablation Experiments A - E."""
    exp_names = list(ablation_results.keys())
    metrics_to_plot = ["accuracy", "f1_score", "roc_auc", "balanced_accuracy"]

    x = np.arange(len(exp_names))
    width = 0.2

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, metric in enumerate(metrics_to_plot):
        values = [ablation_results[exp][metric] for exp in exp_names]
        ax.bar(x + i * width, values, width, label=metric.replace("_", " ").title())

    ax.set_xlabel("Ablation Experiments")
    ax.set_ylabel("Metric Score")
    ax.set_title("Ablation Study Comparison Across Proposed Components")
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(exp_names, rotation=15)
    ax.set_ylim([0.0, 1.05])
    ax.legend(loc="upper right")
    ax.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def run_ablation_study(seed=SEED, fold=DATASET_FOLD, batch_size=BATCH_SIZE):
    set_seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Running Ablation Study on Proposed Architecture Components")
    print(f"Device: {device} | Fold: {fold} | Seed: {seed}")
    print("=" * 70)

    # Load Test DataLoader
    _, _, test_loader = get_breakhis_dataloaders(
        csv_file=CSV_FILE,
        root_dir=DATASET_DIR,
        fold=fold,
        magnification="all",
        batch_size=batch_size,
        num_workers=NUM_WORKERS,
        val_ratio=0.2,
        seed=seed,
        pin_memory=PIN_MEMORY,
    )

    experiments = {
        "Exp_A (Layer 12 Only)": ExpA_DINOv2_FinalLayer().to(device),
        "Exp_B (Layers 4,8,12 + Mean Fusion)": ExpB_SimpleFusion().to(device),
        "Exp_C (Adaptive Fusion + Linear Head)": ExpC_AdaptiveFusion_Base().to(device),
        "Exp_D (Adaptive Fusion + KAN)": ExpD_AdaptiveFusion_KAN().to(device),
        "Exp_E (Adaptive Fusion + Attention + KAN)": ExpE_FullProposed().to(device),
    }

    results = {}

    for name, model in experiments.items():
        print(f"Evaluating {name}...")
        metrics = evaluate_ablation_model(model, test_loader, device)
        results[name] = metrics
        print(f"  Acc: {metrics['accuracy']:.4f} | F1: {metrics['f1_score']:.4f} | ROC-AUC: {metrics['roc_auc']:.4f} | Sens: {metrics['sensitivity']:.4f} | Spec: {metrics['specificity']:.4f}")

    # Save JSON and Plot
    json_path = OUTPUT_DIR / "ablation_results.json"
    plot_path = OUTPUT_DIR / "ablation_comparison.png"

    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    plot_ablation_comparison(results, plot_path)

    print("=" * 70)
    print(f"Ablation Results Saved : {json_path}")
    print(f"Ablation Plot Saved    : {plot_path}")
    print("=" * 70)

    return results


if __name__ == "__main__":
    run_ablation_study()
