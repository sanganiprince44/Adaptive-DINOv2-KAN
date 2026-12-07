import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from configs.config import (
    BATCH_SIZE,
    DATASET_FOLD,
    EPOCHS,
    LEARNING_RATE,
    MAGNIFICATION,
    NUM_WORKERS,
    PIN_MEMORY,
    SEED,
    VAL_RATIO,
)
from models.model import AdaptiveDINOv2KAN
from utils.dataset import get_breakhis_dataloaders
from utils.trainer import ModelTrainer, set_seed
from utils.visualize import visualize_batch

ROOT_DIR = Path(__file__).resolve().parent
DATASET_DIR = ROOT_DIR / "dataset"
CSV_FILE = DATASET_DIR / "folds.csv"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
OUTPUT_DIR = ROOT_DIR / "outputs"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Adaptive-DINOv2-KAN Training Pipeline for BreaKHis Classification"
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="DataLoader batch size")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-2, help="Optimizer weight decay")
    parser.add_argument("--fold", type=int, default=DATASET_FOLD, help="BreaKHis fold number (1-5)")
    parser.add_argument("--mag", type=str, default=str(MAGNIFICATION), help="Magnification (all, 40, 100, 200, 400)")
    parser.add_argument("--val-ratio", type=float, default=VAL_RATIO, help="Validation patient ratio")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed for reproducibility")
    parser.add_argument("--unfreeze-backbone", action="store_true", help="Unfreeze DINOv2 backbone for fine-tuning")
    parser.add_argument("--smoke-test", action="store_true", help="Run 1-epoch smoke test on subset")
    parser.add_argument("--save-name", type=str, default="best_model.pth", help="Checkpoint filename")

    return parser.parse_args()


def run_training(args):
    # 1. Set seed across PyTorch, NumPy, Python
    set_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    mag_val = None if args.mag == "all" else (int(args.mag) if args.mag.isdigit() else args.mag)

    print("=" * 60)
    print(f"Initializing BreaKHis Training Pipeline")
    print(f"Device: {device} | Fold: {args.fold} | Magnification: {args.mag} | Seed: {args.seed}")
    print(f"Backbone: DINOv2 (Frozen: {not args.unfreeze_backbone}) | Classifier: Attention-Guided KAN")
    print("=" * 60)

    # 2. Instantiate DataLoaders
    train_loader, val_loader, test_loader = get_breakhis_dataloaders(
        csv_file=CSV_FILE,
        root_dir=DATASET_DIR,
        fold=args.fold,
        magnification=mag_val,
        batch_size=args.batch_size,
        num_workers=NUM_WORKERS,
        val_ratio=args.val_ratio,
        seed=args.seed,
        pin_memory=PIN_MEMORY,
    )

    train_ds = train_loader.dataset
    val_ds = val_loader.dataset
    test_ds = test_loader.dataset

    if args.smoke_test:
        from torch.utils.data import Subset, DataLoader
        train_subset = Subset(train_ds, list(range(min(32, len(train_ds)))))
        val_subset = Subset(val_ds, list(range(min(16, len(val_ds)))))
        train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=False)
        val_loader = DataLoader(val_subset, batch_size=args.batch_size, shuffle=False)
        print(">> Smoke Test Mode: Using 32-sample training subset and 16-sample validation subset.")

    print(f"Training Images   : {len(train_loader.dataset):5d} | Full Class Dist: {train_ds.get_class_distribution()}")
    print(f"Validation Images : {len(val_loader.dataset):5d} | Full Class Dist: {val_ds.get_class_distribution()}")
    print(f"Testing Images    : {len(test_ds):5d} | Full Class Dist: {test_ds.get_class_distribution()}")
    print("=" * 60)

    # 3. Instantiate Model
    model = AdaptiveDINOv2KAN(
        freeze_backbone=not args.unfreeze_backbone,
    ).to(device)

    # 4. Setup Loss, Optimizer, and LR Scheduler
    criterion = nn.CrossEntropyLoss()

    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # 5. Setup Trainer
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

    # 6. Execute Training Loop or Smoke Test
    num_epochs = 1 if args.smoke_test else args.epochs
    save_filename = "smoke_test_best.pth" if args.smoke_test else args.save_name

    print(f"Starting {'Smoke Test' if args.smoke_test else 'Training'} for {num_epochs} epoch(s)...")

    history = trainer.fit(num_epochs=num_epochs, checkpoint_filename=save_filename, patience=5 if not args.smoke_test else None)

    # Save training history JSON
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    history_file = OUTPUT_DIR / ("smoke_history.json" if args.smoke_test else "history.json")
    with open(history_file, "w") as f:
        json.dump(history, f, indent=2)

    # Find best validation epoch (highest val_f1)
    if history:
        best_rec = max(history, key=lambda x: x.get("val_f1", 0.0))
        print("=" * 60)
        print("TRAINING SUMMARY (BEST VALIDATION EPOCH):")
        print("=" * 60)
        print(f"  Best Epoch                  : {best_rec.get('epoch')}")
        print(f"  Best Validation Loss        : {best_rec.get('val_loss'):.4f}")
        print(f"  Best Validation Accuracy    : {best_rec.get('val_acc')*100:.2f}%")
        print(f"  Best Validation Balanced Acc: {best_rec.get('val_balanced_accuracy', 0.0)*100:.2f}%")
        print(f"  Best Validation F1          : {best_rec.get('val_f1'):.4f}")
        print(f"  Best Validation ROC-AUC     : {best_rec.get('val_roc_auc'):.4f}")

    print("=" * 60)
    print(f"Completed! Best Checkpoint Saved: {CHECKPOINT_DIR / save_filename}")
    print(f"Training History Saved: {history_file}")
    print("=" * 60)

    return trainer, history


if __name__ == "__main__":
    args = parse_args()
    run_training(args)