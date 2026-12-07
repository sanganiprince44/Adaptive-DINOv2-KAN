import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from tqdm import tqdm

from utils.metrics import compute_metrics


def set_seed(seed=42):
    """
    Set random seeds across Python, NumPy, and PyTorch for deterministic reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ModelTrainer:
    """
    Research-Grade PyTorch Trainer for Adaptive-DINOv2-KAN.
    """

    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        criterion=None,
        optimizer=None,
        scheduler=None,
        device=None,
        checkpoint_dir="checkpoints",
        max_grad_norm=1.0,
    ):
        self.device = device or torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.max_grad_norm = max_grad_norm

        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.criterion = criterion or nn.CrossEntropyLoss()

        # Optimizer: Default to AdamW over trainable parameters
        if optimizer is None:
            trainable_params = filter(lambda p: p.requires_grad, self.model.parameters())
            self.optimizer = optim.AdamW(trainable_params, lr=1e-4, weight_decay=1e-2)
        else:
            self.optimizer = optimizer

        self.scheduler = scheduler

    def train_epoch(self):
        """Run one training epoch."""
        self.model.train()
        running_loss = 0.0
        all_targets = []
        all_preds = []
        all_probs = []

        for images, labels in self.train_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()

            logits = self.model(images)
            loss = self.criterion(logits, labels)

            # Check for NaN / Inf loss
            if torch.isnan(loss) or torch.isinf(loss):
                raise ValueError("Loss exploded to NaN or Inf during training.")

            loss.backward()

            # Gradient clipping for numerical stability
            if self.max_grad_norm is not None and self.max_grad_norm > 0:
                nn.utils.clip_grad_norm_(
                    filter(lambda p: p.requires_grad, self.model.parameters()),
                    self.max_grad_norm
                )

            self.optimizer.step()

            running_loss += loss.item() * images.size(0)

            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = torch.argmax(logits, dim=1)

            all_targets.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.detach().cpu().numpy())

        epoch_loss = running_loss / len(self.train_loader.dataset)
        metrics = compute_metrics(all_targets, all_preds, all_probs)
        metrics["loss"] = epoch_loss

        return metrics

    @torch.no_grad()
    def evaluate(self, data_loader=None):
        """Run evaluation on validation or test dataloader."""
        if data_loader is None:
            data_loader = self.val_loader

        self.model.eval()
        running_loss = 0.0
        all_targets = []
        all_preds = []
        all_probs = []

        for images, labels in data_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)

            logits = self.model(images)
            loss = self.criterion(logits, labels)

            running_loss += loss.item() * images.size(0)

            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = torch.argmax(logits, dim=1)

            all_targets.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

        eval_loss = running_loss / len(data_loader.dataset)
        metrics = compute_metrics(all_targets, all_preds, all_probs)
        metrics["loss"] = eval_loss

        return metrics

    def save_checkpoint(self, filename="best_model.pth", epoch=0, best_metric=0.0):
        """Save model checkpoint dictionary."""
        filepath = self.checkpoint_dir / filename
        state = {
            "epoch": epoch,
            "best_metric": best_metric,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }
        if self.scheduler is not None:
            state["scheduler_state_dict"] = self.scheduler.state_dict()

        torch.save(state, filepath)
        return str(filepath)

    def load_checkpoint(self, filename="best_model.pth"):
        """Load model checkpoint dictionary."""
        filepath = self.checkpoint_dir / filename
        if not filepath.is_file():
            raise FileNotFoundError(f"Checkpoint file {filepath} not found.")

        state = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(state["model_state_dict"])

        if "optimizer_state_dict" in state and self.optimizer is not None:
            self.optimizer.load_state_dict(state["optimizer_state_dict"])
        if "scheduler_state_dict" in state and self.scheduler is not None:
            self.scheduler.load_state_dict(state["scheduler_state_dict"])

        return state

    def fit(self, num_epochs=30, checkpoint_filename="best_model.pth", patience=5, metric_key="balanced_accuracy"):
        """Run full training and validation loop for specified epochs with early stopping."""
        history = []
        best_val_score = float("-inf")
        best_epoch = 1
        epochs_no_improve = 0

        for epoch in range(1, num_epochs + 1):
            train_metrics = self.train_epoch()
            val_metrics = self.evaluate(self.val_loader)

            if self.scheduler is not None:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_metrics["loss"])
                else:
                    self.scheduler.step()

            epoch_record = {
                "epoch": epoch,
                "train_loss": float(train_metrics["loss"]),
                "train_acc": float(train_metrics["accuracy"]),
                "val_loss": float(val_metrics["loss"]),
                "val_acc": float(val_metrics["accuracy"]),
                "val_precision": float(val_metrics["precision"]),
                "val_recall": float(val_metrics["recall"]),
                "val_f1": float(val_metrics["f1_score"]),
                "val_balanced_accuracy": float(val_metrics["balanced_accuracy"]),
                "val_roc_auc": float(val_metrics["roc_auc"]),
            }
            history.append(epoch_record)

            val_score = val_metrics.get(metric_key, val_metrics["balanced_accuracy"])
            print(
                f"Epoch {epoch:02d}/{num_epochs:02d} | "
                f"Train Loss: {train_metrics['loss']:.4f} Acc: {train_metrics['accuracy']*100:.2f}% | "
                f"Val Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['accuracy']*100:.2f}% "
                f"F1: {val_metrics['f1_score']:.4f} BAcc: {val_metrics['balanced_accuracy']*100:.2f}% AUC: {val_metrics['roc_auc']:.4f}",
                flush=True,
            )

            # Save incremental history
            try:
                out_history_file = Path("outputs") / "history.json"
                out_history_file.parent.mkdir(parents=True, exist_ok=True)
                with open(out_history_file, "w") as f:
                    json.dump(history, f, indent=2)
            except Exception:
                pass

            if val_score > best_val_score:
                best_val_score = val_score
                best_epoch = epoch
                epochs_no_improve = 0
                self.save_checkpoint(filename=checkpoint_filename, epoch=epoch, best_metric=best_val_score)
                print(
                    f"  --> Improved validation {metric_key}! Saved best checkpoint to '{checkpoint_filename}' (Val {metric_key}: {best_val_score:.4f})",
                    flush=True,
                )
            else:
                epochs_no_improve += 1
                if patience is not None and patience > 0 and epochs_no_improve >= patience:
                    print(
                        f"Early stopping triggered at epoch {epoch} (no validation improvement for {patience} consecutive epochs).",
                        flush=True,
                    )
                    break

        # Save final model checkpoint at the end of training
        self.save_checkpoint(filename="final_model.pth", epoch=len(history), best_metric=best_val_score)
        print(f"Saved final training checkpoint to 'final_model.pth'", flush=True)

        return history
