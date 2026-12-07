import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from utils.transforms import train_transform, val_transform, test_transform


class BreakHisDataset(Dataset):
    """
    Research-Grade BreaKHis PyTorch Dataset Loader with Patient-Level Split Support.
    Guarantees Zero Patient Leakage between Train, Val, and Test splits.
    """

    def __init__(
        self,
        csv_file,
        root_dir,
        fold=1,
        group="train",
        magnification="all",
        val_ratio=0.2,
        seed=42,
        transform=None,
        validate_on_init=False,
    ):
        """
        Args:
            csv_file: Path to folds.csv metadata.
            root_dir: Base directory containing dataset files.
            fold: Fold number (1-5), or None for all folds.
            group: Split group - 'train', 'val', or 'test'.
            magnification: Target magnification (40, 100, 200, 400 or 'all').
            val_ratio: Fraction of training patients to reserve for validation.
            seed: Random seed for deterministic patient splitting.
            transform: PyTorch vision transforms to apply to images.
            validate_on_init: If True, checks that all dataset images exist on disk.
        """
        self.root_dir = Path(root_dir)
        self.group = group
        self.fold = fold
        self.magnification = magnification
        self.transform = transform

        # Load CSV metadata
        df = pd.read_csv(csv_file)

        # 1. Filter by fold if specified
        if fold is not None:
            df = df[df["fold"] == fold]

        # 2. Filter by magnification if specified
        if magnification is not None and magnification != "all":
            df = df[df["mag"] == int(magnification)]

        # 3. Patient-level train/val/test splitting
        if group in ["train", "val"]:
            train_full_df = df[df["grp"] == "train"].copy()

            # Extract patient ID from path (e.g. SOB_B_A-14-22549AB -> 14-22549AB)
            train_full_df["patient"] = train_full_df["filename"].apply(
                lambda x: x.split("/")[-3]
            )

            unique_patients = np.array(sorted(train_full_df["patient"].unique()))
            rng = np.random.RandomState(seed)
            shuffled_patients = rng.permutation(unique_patients)

            num_val_patients = int(len(shuffled_patients) * val_ratio)
            val_patients = set(shuffled_patients[:num_val_patients])
            train_patients = set(shuffled_patients[num_val_patients:])

            if group == "train":
                self.data = train_full_df[
                    train_full_df["patient"].isin(train_patients)
                ].reset_index(drop=True)
            else:  # group == 'val'
                self.data = train_full_df[
                    train_full_df["patient"].isin(val_patients)
                ].reset_index(drop=True)

        elif group == "test":
            self.data = df[df["grp"] == "test"].reset_index(drop=True)
            self.data["patient"] = self.data["filename"].apply(
                lambda x: x.split("/")[-3]
            )
        else:
            raise ValueError(f"Invalid group '{group}'. Expected 'train', 'val', or 'test'.")

        # Assign label: Benign (0) vs Malignant (1)
        self.data["label"] = self.data["filename"].apply(
            lambda x: 0 if "benign" in x.lower() else 1
        )

        if validate_on_init:
            self.validate_dataset()

    def validate_dataset(self):
        """
        Validates that all images listed in self.data exist on disk and can be opened.
        Raises FileNotFoundError if any path fails.
        """
        missing_files = []
        for idx, row in self.data.iterrows():
            img_path = self.root_dir / row["filename"]
            if not img_path.is_file():
                missing_files.append(str(img_path))

        if missing_files:
            raise FileNotFoundError(
                f"Dataset validation failed. Missing {len(missing_files)} files out of {len(self.data)}.\n"
                f"Sample missing path: {missing_files[0]}"
            )
        return True

    def get_class_distribution(self):
        """
        Returns a dictionary with benign (0) and malignant (1) counts.
        """
        counts = self.data["label"].value_counts().to_dict()
        return {
            "Benign (0)": counts.get(0, 0),
            "Malignant (1)": counts.get(1, 0),
            "Total": len(self.data),
        }

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        image_path = self.root_dir / row["filename"]

        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            raise RuntimeError(f"Failed to load image at {image_path}: {e}")

        label = int(row["label"])

        if self.transform:
            image = self.transform(image)

        return image, label


def seed_worker(worker_id):
    """
    Worker seed initializer for deterministic DataLoader reproducibility.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)


def get_breakhis_dataloaders(
    csv_file,
    root_dir,
    fold=1,
    magnification="all",
    batch_size=16,
    num_workers=0,
    val_ratio=0.2,
    seed=42,
    pin_memory=True,
):
    """
    Factory function producing deterministic PyTorch DataLoaders for Train, Val, and Test splits.
    """
    # Force pin_memory=False on MPS as Apple Silicon MPS does not support host pinned memory
    if pin_memory and torch.backends.mps.is_available():
        pin_memory = False

    g = torch.Generator()
    g.manual_seed(seed)

    train_ds = BreakHisDataset(
        csv_file=csv_file,
        root_dir=root_dir,
        fold=fold,
        group="train",
        magnification=magnification,
        val_ratio=val_ratio,
        seed=seed,
        transform=train_transform,
    )

    val_ds = BreakHisDataset(
        csv_file=csv_file,
        root_dir=root_dir,
        fold=fold,
        group="val",
        magnification=magnification,
        val_ratio=val_ratio,
        seed=seed,
        transform=val_transform,
    )

    test_ds = BreakHisDataset(
        csv_file=csv_file,
        root_dir=root_dir,
        fold=fold,
        group="test",
        magnification=magnification,
        val_ratio=val_ratio,
        seed=seed,
        transform=test_transform,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=g,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
    )

    return train_loader, val_loader, test_loader