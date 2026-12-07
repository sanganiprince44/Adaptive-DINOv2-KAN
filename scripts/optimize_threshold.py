import os
import sys
import tempfile
from pathlib import Path

os.environ["MPLCONFIGDIR"] = os.environ.get(
    "MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib_cache")
)
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import json
import pandas as pd
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from configs.config import BATCH_SIZE, DATASET_FOLD, SEED, VAL_RATIO
from models.model import AdaptiveDINOv2KAN
from utils.dataset import BreakHisDataset
from utils.transforms import val_transform
from utils.trainer import set_seed
from torch.utils.data import DataLoader

DATASET_DIR = ROOT_DIR / "dataset"
CSV_FILE = DATASET_DIR / "folds.csv"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
OUTPUT_DIR = ROOT_DIR / "outputs" / "analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_threshold_sweep(model, dataloader, device, model_name="Winning Model"):
    model.eval()
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)[:, 1]  # P(Malignant = 1)
            all_targets.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    y_true = np.array(all_targets, dtype=int)
    y_prob = np.array(all_probs, dtype=float)

    thresholds = np.arange(0.10, 0.95, 0.05)
    records = []

    print("\n" + "=" * 90)
    print(f"VALIDATION SET DECISION THRESHOLD SWEEP: {model_name}")
    print("=" * 90)
    print(f"{'Threshold':<10} | {'Val Acc':<9} | {'Val BAcc':<9} | {'Malignant Sens':<15} | {'Benign Spec':<12} | {'Precision':<10} | {'F1-Score':<9} | {'FP':<5} | {'FN':<5}")
    print("-" * 90)

    for tau in thresholds:
        y_pred = (y_prob >= tau).astype(int)
        acc = accuracy_score(y_true, y_pred)
        bal_acc = balanced_accuracy_score(y_true, y_pred)
        sens = recall_score(y_true, y_pred, zero_division=0)
        prec = precision_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        records.append({
            "threshold": round(float(tau), 2),
            "val_accuracy": float(acc),
            "val_balanced_accuracy": float(bal_acc),
            "val_sensitivity": float(sens),
            "val_specificity": float(spec),
            "val_precision": float(prec),
            "val_f1": float(f1),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        })

        print(f"{tau:<10.2f} | {acc*100:<8.2f}% | {bal_acc*100:<8.2f}% | {sens*100:<14.2f}% | {spec*100:<11.2f}% | {prec:<10.4f} | {f1:<9.4f} | {fp:<5d} | {fn:<5d}")

    df = pd.DataFrame(records)
    csv_file = OUTPUT_DIR / f"threshold_sweep_{model_name.lower().replace(' ', '_')}.csv"
    df.to_csv(csv_file, index=False)
    print("=" * 90)
    print(f"Saved threshold sweep results to {csv_file}")

    # Identify optimal threshold based on validation balanced accuracy with sensitivity >= 90%
    valid_candidates = df[df["val_sensitivity"] >= 0.90]
    if not valid_candidates.empty:
        best_candidate = valid_candidates.sort_values(by=["val_balanced_accuracy", "val_f1"], ascending=False).iloc[0]
    else:
        best_candidate = df.sort_values(by=["val_balanced_accuracy", "val_f1"], ascending=False).iloc[0]

    print(f"\nOPTIMAL THRESHOLD SELECTED ON VALIDATION SET:")
    print(f"  Selected Threshold   : tau = {best_candidate['threshold']:.2f}")
    print(f"  Val Balanced Accuracy: {best_candidate['val_balanced_accuracy']*100:.2f}%")
    print(f"  Val Malignant Sens   : {best_candidate['val_sensitivity']*100:.2f}%")
    print(f"  Val Benign Spec      : {best_candidate['val_specificity']*100:.2f}%")
    print(f"  Val Accuracy         : {best_candidate['val_accuracy']*100:.2f}%")
    print(f"  Val F1-Score         : {best_candidate['val_f1']:.4f}")
    print(f"  False Positives      : {best_candidate['fp']} (out of 299 benign)")
    print(f"  False Negatives      : {best_candidate['fn']} (out of 730 malignant)")
    print("=" * 90)

    return best_candidate.to_dict(), df


def main():
    set_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # Load Validation Set ONLY
    val_ds = BreakHisDataset(
        csv_file=CSV_FILE,
        root_dir=DATASET_DIR,
        fold=DATASET_FOLD,
        group="val",
        magnification="all",
        val_ratio=VAL_RATIO,
        seed=SEED,
        transform=val_transform,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    # 1. Sweep on winning model (exp2_class_weighted.pth)
    model = AdaptiveDINOv2KAN(freeze_backbone=True).to(device)
    chk = CHECKPOINT_DIR / "exp2_class_weighted.pth"
    state = torch.load(chk, map_location=device)
    model.load_state_dict(state["model_state_dict"])

    best_opt, df_opt = evaluate_threshold_sweep(
        model, val_loader, device, model_name="Exp2 Class Weighted Model"
    )

    # Save selected threshold configuration to JSON
    config_out = CHECKPOINT_DIR / "selected_threshold_config.json"
    threshold_config = {
        "winning_checkpoint": "exp2_class_weighted.pth",
        "optimal_threshold": float(best_opt["threshold"]),
        "selection_criterion": "Max Val Balanced Accuracy subject to Val Sensitivity >= 90%",
        "val_metrics_at_threshold": best_opt,
    }
    with open(config_out, "w") as f:
        json.dump(threshold_config, f, indent=2)

    print(f"Frozen threshold configuration saved to: {config_out}")


if __name__ == "__main__":
    main()
