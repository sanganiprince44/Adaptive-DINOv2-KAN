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


def compute_metrics(y_true, y_pred, y_probs=None):
    """
    Computes comprehensive research-grade binary classification metrics for histopathology evaluation.

    Args:
        y_true: Ground truth binary labels (list, 1D numpy array, or PyTorch tensor).
        y_pred: Predicted binary labels (list, 1D numpy array, or PyTorch tensor).
        y_probs: Predicted positive class (Malignant=1) probabilities.

    Returns:
        dict containing:
            - accuracy
            - precision
            - recall (sensitivity)
            - specificity
            - f1_score
            - balanced_accuracy
            - roc_auc
            - confusion_matrix [[TN, FP], [FN, TP]]
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()
    if isinstance(y_probs, torch.Tensor):
        y_probs = y_probs.cpu().numpy()

    y_true = np.array(y_true, dtype=int)
    y_pred = np.array(y_pred, dtype=int)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)  # Sensitivity
    f1 = f1_score(y_true, y_pred, zero_division=0)
    bal_acc = balanced_accuracy_score(y_true, y_pred)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    else:
        spec = 0.0

    roc_auc = 0.5
    if y_probs is not None and len(np.unique(y_true)) > 1:
        try:
            roc_auc = roc_auc_score(y_true, y_probs)
        except Exception:
            roc_auc = 0.5

    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "sensitivity": float(rec),
        "specificity": float(spec),
        "f1_score": float(f1),
        "balanced_accuracy": float(bal_acc),
        "roc_auc": float(roc_auc),
        "total_samples": int(len(y_true)),
        "confusion_matrix": cm.tolist(),
    }
