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
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, WeightedRandomSampler

from configs.config import BATCH_SIZE, DATASET_FOLD, NUM_WORKERS, SEED, VAL_RATIO
from models.model import AdaptiveDINOv2KAN
from utils.dataset import BreakHisDataset, seed_worker
from utils.metrics import compute_metrics
from utils.trainer import ModelTrainer, set_seed
from utils.transforms import train_transform, histopathology_train_transform, val_transform

DATASET_DIR = ROOT_DIR / "dataset"
CSV_FILE = DATASET_DIR / "folds.csv"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
OUTPUT_DIR = ROOT_DIR / "outputs"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def get_dataloaders(
    train_tf=train_transform,
    use_sampler=False,
    batch_size=BATCH_SIZE,
    seed=SEED,
):
    g = torch.Generator()
    g.manual_seed(seed)

    train_ds = BreakHisDataset(
        csv_file=CSV_FILE,
        root_dir=DATASET_DIR,
        fold=DATASET_FOLD,
        group="train",
        magnification="all",
        val_ratio=VAL_RATIO,
        seed=seed,
        transform=train_tf,
    )

    val_ds = BreakHisDataset(
        csv_file=CSV_FILE,
        root_dir=DATASET_DIR,
        fold=DATASET_FOLD,
        group="val",
        magnification="all",
        val_ratio=VAL_RATIO,
        seed=seed,
        transform=val_transform,
    )

    if use_sampler:
        labels = train_ds.data["label"].values
        class_counts = np.bincount(labels)
        class_weights = 1.0 / class_counts
        sample_weights = class_weights[labels]
        sampler = WeightedRandomSampler(
            weights=torch.tensor(sample_weights, dtype=torch.float),
            num_samples=len(sample_weights),
            replacement=True,
            generator=g,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=NUM_WORKERS,
            pin_memory=False,
            worker_init_fn=seed_worker,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=False,
            worker_init_fn=seed_worker,
            generator=g,
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False,
        worker_init_fn=seed_worker,
    )

    return train_loader, val_loader


def run_experiment(
    exp_name,
    checkpoint_filename,
    criterion,
    train_transform_fn,
    use_sampler=False,
    lr=1e-4,
    weight_decay=1e-2,
    epochs=15,
    patience=5,
    device=None,
    seed=SEED,
):
    print("\n" + "=" * 75)
    print(f"STARTING EXPERIMENT: {exp_name}")
    print(f"Checkpoint: {checkpoint_filename} | LR: {lr} | Weight Decay: {weight_decay} | Sampler: {use_sampler}")
    print("=" * 75)

    set_seed(seed)
    train_loader, val_loader = get_dataloaders(
        train_tf=train_transform_fn,
        use_sampler=use_sampler,
        seed=seed,
    )

    model = AdaptiveDINOv2KAN(freeze_backbone=True).to(device)

    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    trainer = ModelTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        checkpoint_dir=CHECKPOINT_DIR,
    )

    history = trainer.fit(
        num_epochs=epochs,
        checkpoint_filename=checkpoint_filename,
        patience=patience,
        metric_key="balanced_accuracy",
    )

    best_state = trainer.load_checkpoint(filename=checkpoint_filename)
    best_epoch = best_state.get("epoch", 1)
    val_metrics = trainer.evaluate(val_loader)

    print("-" * 75)
    print(f"COMPLETED {exp_name} (Best Epoch: {best_epoch}):")
    print(f"  Val Accuracy         : {val_metrics['accuracy']*100:.2f}%")
    print(f"  Val Balanced Accuracy: {val_metrics['balanced_accuracy']*100:.2f}%")
    print(f"  Val Malignant Sens   : {val_metrics['recall']*100:.2f}%")
    print(f"  Val Benign Spec      : {val_metrics['specificity']*100:.2f}%")
    print(f"  Val Precision        : {val_metrics['precision']:.4f}")
    print(f"  Val F1-Score         : {val_metrics['f1_score']:.4f}")
    print(f"  Val ROC-AUC          : {val_metrics['roc_auc']:.4f}")
    print(f"  Val Confusion Matrix : {val_metrics['confusion_matrix']}")
    print("-" * 75)

    return {
        "experiment": exp_name,
        "checkpoint": checkpoint_filename,
        "best_epoch": int(best_epoch),
        "val_accuracy": float(val_metrics["accuracy"]),
        "val_balanced_accuracy": float(val_metrics["balanced_accuracy"]),
        "val_sensitivity": float(val_metrics["recall"]),
        "val_specificity": float(val_metrics["specificity"]),
        "val_precision": float(val_metrics["precision"]),
        "val_f1": float(val_metrics["f1_score"]),
        "val_roc_auc": float(val_metrics["roc_auc"]),
        "val_cm": val_metrics["confusion_matrix"],
    }


def main():
    set_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using compute device: {device}")

    class_weights = torch.tensor([1.6948, 0.7092], dtype=torch.float, device=device)

    experiments_summary = []

    # 1. Baseline Reference Evaluation on Validation Split
    _, val_loader = get_dataloaders(train_tf=train_transform, use_sampler=False)
    base_model = AdaptiveDINOv2KAN(freeze_backbone=True).to(device)
    base_state = torch.load(CHECKPOINT_DIR / "best_model.pth", map_location=device)
    base_model.load_state_dict(base_state["model_state_dict"])
    base_model.eval()

    all_t, all_p, all_prob = [], [], []
    with torch.no_grad():
        for imgs, lbls in val_loader:
            imgs = imgs.to(device)
            logits = base_model(imgs)
            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = torch.argmax(logits, dim=1)
            all_t.extend(lbls.numpy())
            all_p.extend(preds.cpu().numpy())
            all_prob.extend(probs.cpu().numpy())
    base_m = compute_metrics(all_t, all_p, all_prob)
    experiments_summary.append({
        "experiment": "1. Current Baseline (Unweighted)",
        "checkpoint": "best_model.pth",
        "best_epoch": int(base_state.get("epoch", 9)),
        "val_accuracy": float(base_m["accuracy"]),
        "val_balanced_accuracy": float(base_m["balanced_accuracy"]),
        "val_sensitivity": float(base_m["recall"]),
        "val_specificity": float(base_m["specificity"]),
        "val_precision": float(base_m["precision"]),
        "val_f1": float(base_m["f1_score"]),
        "val_roc_auc": float(base_m["roc_auc"]),
        "val_cm": base_m["confusion_matrix"],
    })

    # 2. Phase 4 - Strategy A: Class-Weighted CrossEntropyLoss
    exp2_res = run_experiment(
        exp_name="2. Class-Weighted Loss",
        checkpoint_filename="exp2_class_weighted.pth",
        criterion=nn.CrossEntropyLoss(weight=class_weights),
        train_transform_fn=train_transform,
        use_sampler=False,
        lr=1e-4,
        weight_decay=1e-2,
        device=device,
    )
    experiments_summary.append(exp2_res)

    # 3. Phase 4 - Strategy B: Balanced Random Sampler
    exp3_res = run_experiment(
        exp_name="3. Balanced Random Sampler",
        checkpoint_filename="exp3_balanced_sampler.pth",
        criterion=nn.CrossEntropyLoss(),
        train_transform_fn=train_transform,
        use_sampler=True,
        lr=1e-4,
        weight_decay=1e-2,
        device=device,
    )
    experiments_summary.append(exp3_res)

    # 4. Phase 5: Histopathology-Safe Augmentation
    exp4_res = run_experiment(
        exp_name="4. Histopathology Augmentation",
        checkpoint_filename="exp4_histopathology_aug.pth",
        criterion=nn.CrossEntropyLoss(),
        train_transform_fn=histopathology_train_transform,
        use_sampler=False,
        lr=1e-4,
        weight_decay=1e-2,
        device=device,
    )
    experiments_summary.append(exp4_res)

    # 5. Phase 6: Regularization & Weight Decay Tuning
    exp5_res = run_experiment(
        exp_name="5. Higher Regularization (WD=0.1, LR=5e-5)",
        checkpoint_filename="exp5_regularization.pth",
        criterion=nn.CrossEntropyLoss(),
        train_transform_fn=train_transform,
        use_sampler=False,
        lr=5e-5,
        weight_decay=0.1,
        device=device,
    )
    experiments_summary.append(exp5_res)

    # 6. Best Combination Strategy
    exp6_res = run_experiment(
        exp_name="6. Best Combination (Weighted Loss + Histo Aug + Regularization)",
        checkpoint_filename="exp6_best_combination.pth",
        criterion=nn.CrossEntropyLoss(weight=class_weights),
        train_transform_fn=histopathology_train_transform,
        use_sampler=False,
        lr=5e-5,
        weight_decay=0.05,
        device=device,
    )
    experiments_summary.append(exp6_res)

    df_results = pd.DataFrame(experiments_summary)
    csv_out = ROOT_DIR / "EXPERIMENT_RESULTS.csv"
    df_results.to_csv(csv_out, index=False)

    print("\n" + "=" * 85)
    print("ALL VALIDATION EXPERIMENTS COMPLETED. SUMMARY TABLE:")
    print("=" * 85)
    print(df_results[["experiment", "best_epoch", "val_accuracy", "val_balanced_accuracy", "val_sensitivity", "val_specificity", "val_f1", "val_roc_auc"]].to_string(index=False))
    print("=" * 85)
    print(f"Results successfully saved to: {csv_out}")


if __name__ == "__main__":
    main()
