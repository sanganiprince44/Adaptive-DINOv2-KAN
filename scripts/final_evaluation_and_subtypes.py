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
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    auc,
    classification_report,
    ConfusionMatrixDisplay,
)

from configs.config import BATCH_SIZE, DATASET_FOLD, SEED
from models.model import AdaptiveDINOv2KAN
from utils.dataset import BreakHisDataset
from utils.transforms import val_transform
from utils.trainer import set_seed
from torch.utils.data import DataLoader
from explainability import compute_spatial_saliency, denormalize_image, overlay_heatmap

DATASET_DIR = ROOT_DIR / "dataset"
CSV_FILE = DATASET_DIR / "folds.csv"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
OUTPUT_DIR = ROOT_DIR / "outputs" / "improved_model"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    set_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    # 1. Load Official Untouched Test Split (2,904 images)
    test_ds = BreakHisDataset(
        csv_file=CSV_FILE,
        root_dir=DATASET_DIR,
        fold=DATASET_FOLD,
        group="test",
        magnification="all",
        transform=val_transform,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    print(f"Official Test Dataset Length: {len(test_ds)}")
    print(f"Class Distribution: {test_ds.get_class_distribution()}")

    # 2. Load Winning Model (exp2_class_weighted.pth)
    model = AdaptiveDINOv2KAN(freeze_backbone=True).to(device)
    chk_path = CHECKPOINT_DIR / "exp2_class_weighted.pth"
    state = torch.load(chk_path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    # Also load baseline model for comparison
    base_model = AdaptiveDINOv2KAN(freeze_backbone=True).to(device)
    base_state = torch.load(CHECKPOINT_DIR / "best_model.pth", map_location=device)
    base_model.load_state_dict(base_state["model_state_dict"])
    base_model.eval()

    # 3. Single-Pass Inference on Test Set
    all_targets = []
    all_probs = []
    all_preds = []
    all_base_probs = []
    all_base_preds = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            # Improved model
            logits = model(images)
            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = torch.argmax(logits, dim=1)
            all_targets.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

            # Baseline model
            base_logits = base_model(images)
            base_probs = torch.softmax(base_logits, dim=1)[:, 1]
            base_preds = torch.argmax(base_logits, dim=1)
            all_base_probs.extend(base_probs.cpu().numpy())
            all_base_preds.extend(base_preds.cpu().numpy())

    y_true = np.array(all_targets, dtype=int)
    y_prob = np.array(all_probs, dtype=float)
    y_pred = np.array(all_preds, dtype=int)

    base_prob = np.array(all_base_probs, dtype=float)
    base_pred = np.array(all_base_preds, dtype=int)

    # 4. Compute Test Metrics
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    sens = recall_score(y_true, y_pred, zero_division=0)
    prec = precision_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp)
    roc_auc = roc_auc_score(y_true, y_prob)

    precisions, recalls, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(recalls, precisions)

    # Baseline metrics
    b_acc = accuracy_score(y_true, base_pred)
    b_bal_acc = balanced_accuracy_score(y_true, base_pred)
    b_sens = recall_score(y_true, base_pred, zero_division=0)
    b_prec = precision_score(y_true, base_pred, zero_division=0)
    b_f1 = f1_score(y_true, base_pred, zero_division=0)
    b_cm = confusion_matrix(y_true, base_pred, labels=[0, 1])
    b_tn, b_fp, b_fn, b_tp = b_cm.ravel()
    b_spec = b_tn / (b_tn + b_fp)
    b_roc_auc = roc_auc_score(y_true, base_prob)
    b_precisions, b_recalls, _ = precision_recall_curve(y_true, base_prob)
    b_pr_auc = auc(b_recalls, b_precisions)

    print("\n" + "=" * 80)
    print("PHASE 10: FINAL OFFICIAL TEST SET EVALUATION")
    print("=" * 80)
    print(f"{'Metric':<25} | {'Baseline (best_model)':<22} | {'Improved (exp2)':<22} | {'Delta':<10}")
    print("-" * 80)
    print(f"{'Accuracy':<25} | {b_acc*100:<21.2f}% | {acc*100:<21.2f}% | {(acc - b_acc)*100:+.2f}%")
    print(f"{'Balanced Accuracy':<25} | {b_bal_acc*100:<21.2f}% | {bal_acc*100:<21.2f}% | {(bal_acc - b_bal_acc)*100:+.2f}%")
    print(f"{'Sensitivity / Recall':<25} | {b_sens*100:<21.2f}% | {sens*100:<21.2f}% | {(sens - b_sens)*100:+.2f}%")
    print(f"{'Specificity (Benign)':<25} | {b_spec*100:<21.2f}% | {spec*100:<21.2f}% | {(spec - b_spec)*100:+.2f}%")
    print(f"{'Precision':<25} | {b_prec:<22.4f} | {prec:<22.4f} | {prec - b_prec:+.4f}")
    print(f"{'F1-Score':<25} | {b_f1:<22.4f} | {f1:<22.4f} | {f1 - b_f1:+.4f}")
    print(f"{'ROC-AUC':<25} | {b_roc_auc:<22.4f} | {roc_auc:<22.4f} | {roc_auc - b_roc_auc:+.4f}")
    print(f"{'PR-AUC':<25} | {b_pr_auc:<22.4f} | {pr_auc:<22.4f} | {pr_auc - b_pr_auc:+.4f}")
    print(f"{'False Positives (FP)':<25} | {b_fp:<22d} | {fp:<22d} | {fp - b_fp:+d}")
    print(f"{'False Negatives (FN)':<25} | {b_fn:<22d} | {fn:<22d} | {fn - b_fn:+d}")
    print("=" * 80)

    # 5. Visualizations: Confusion Matrix, ROC, PR Curve
    # Confusion Matrix Plot
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Benign (0)", "Malignant (1)"])
    disp.plot(cmap=plt.cm.Blues, ax=ax, values_format="d")
    ax.set_title("Improved Adaptive-DINOv2-KAN Test Set Confusion Matrix")
    plt.tight_layout()
    cm_path = OUTPUT_DIR / "final_test_confusion_matrix.png"
    plt.savefig(cm_path, dpi=300)
    plt.close(fig)

    # ROC Curve Plot
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    b_fpr, b_tpr, _ = roc_curve(y_true, base_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#2563eb", lw=2, label=f"Improved Model (AUC = {roc_auc:.4f})")
    ax.plot(b_fpr, b_tpr, color="#9333ea", lw=2, linestyle="--", label=f"Baseline Model (AUC = {b_roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#64748b", lw=1.5, linestyle=":")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("Receiver Operating Characteristic (ROC) Comparison")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    roc_path = OUTPUT_DIR / "final_test_roc_comparison.png"
    plt.savefig(roc_path, dpi=300)
    plt.close(fig)

    # PR Curve Plot
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recalls, precisions, color="#10b981", lw=2, label=f"Improved Model (PR-AUC = {pr_auc:.4f})")
    ax.plot(b_recalls, b_precisions, color="#f59e0b", lw=2, linestyle="--", label=f"Baseline Model (PR-AUC = {b_pr_auc:.4f})")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall (PR) Curve Comparison")
    ax.legend(loc="lower left")
    ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    pr_path = OUTPUT_DIR / "final_test_pr_comparison.png"
    plt.savefig(pr_path, dpi=300)
    plt.close(fig)

    # 6. PHASE 11: Subtype Breakdown Analysis
    subtype_rows = []
    for idx in range(len(test_ds)):
        row = test_ds.data.iloc[idx]
        filename = row["filename"]
        parts = filename.split("/")
        category = parts[4]  # benign or malignant
        subtype = parts[5]   # e.g., adenosis, ductal_carcinoma, etc.
        patient = row["patient"]
        true_lbl = int(row["label"])
        pred_lbl = int(y_pred[idx])
        prob_m = float(y_prob[idx])

        subtype_rows.append({
            "filename": filename,
            "category": category,
            "subtype": subtype,
            "patient": patient,
            "true_label": true_lbl,
            "pred_label": pred_lbl,
            "prob_malignant": prob_m,
            "correct": int(true_lbl == pred_lbl),
        })

    df_sub = pd.DataFrame(subtype_rows)
    sub_summary = []
    print("\n" + "=" * 90)
    print("PHASE 11: SUBTYPE PERFORMANCE BREAKDOWN (OFFICIAL TEST SET)")
    print("=" * 90)
    print(f"{'Subtype':<25} | {'Category':<10} | {'Total':<6} | {'Correct':<8} | {'Accuracy/Spec/Sens':<20} | {'FP Count':<9} | {'FN Count':<9}")
    print("-" * 90)

    for subtype, group in df_sub.groupby("subtype"):
        cat = group["category"].iloc[0].capitalize()
        total = len(group)
        correct = group["correct"].sum()
        rate = (correct / total) * 100
        fp_cnt = (group["pred_label"] == 1).sum() if cat == "Benign" else 0
        fn_cnt = (group["pred_label"] == 0).sum() if cat == "Malignant" else 0

        sub_summary.append({
            "subtype": subtype,
            "category": cat,
            "total_images": int(total),
            "correct_predictions": int(correct),
            "accuracy_percent": float(rate),
            "false_positives": int(fp_cnt),
            "false_negatives": int(fn_cnt),
        })
        print(f"{subtype:<25} | {cat:<10} | {total:<6d} | {correct:<8d} | {rate:<19.2f}% | {fp_cnt:<9d} | {fn_cnt:<9d}")

    df_sub_summary = pd.DataFrame(sub_summary)
    sub_csv = OUTPUT_DIR / "subtype_analysis_results.csv"
    df_sub_summary.to_csv(sub_csv, index=False)
    print("=" * 90)
    print(f"Subtype analysis saved to: {sub_csv}")

    # 7. Save Final Test Metrics JSON
    final_metrics_payload = {
        "model": "Adaptive-DINOv2-KAN (Class-Weighted Loss)",
        "checkpoint": "checkpoints/exp2_class_weighted.pth",
        "total_test_samples": int(len(y_true)),
        "accuracy": float(acc),
        "balanced_accuracy": float(bal_acc),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "precision": float(prec),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "confusion_matrix": cm.tolist(),
        "baseline_comparison": {
            "baseline_accuracy": float(b_acc),
            "baseline_balanced_accuracy": float(b_bal_acc),
            "baseline_sensitivity": float(b_sens),
            "baseline_specificity": float(b_spec),
            "baseline_precision": float(b_prec),
            "baseline_f1": float(b_f1),
            "baseline_roc_auc": float(b_roc_auc),
            "baseline_pr_auc": float(b_pr_auc),
            "baseline_confusion_matrix": b_cm.tolist(),
        }
    }
    metrics_json_path = OUTPUT_DIR / "final_evaluation_metrics.json"
    with open(metrics_json_path, "w") as f:
        json.dump(final_metrics_payload, f, indent=2)

    print(f"Saved final evaluation JSON to: {metrics_json_path}")


if __name__ == "__main__":
    main()
