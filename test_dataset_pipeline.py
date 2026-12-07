import unittest
from pathlib import Path
import torch
import pandas as pd

from configs.config import BATCH_SIZE, DATASET_FOLD, SEED, VAL_RATIO
from utils.dataset import BreakHisDataset, get_breakhis_dataloaders
from utils.transforms import train_transform, val_transform


class TestBreakHisDataPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.root_dir = Path(__file__).resolve().parent / "dataset"
        cls.csv_file = cls.root_dir / "folds.csv"

    def test_csv_parsing_and_existence(self):
        """1. Verify CSV parsing and path resolution."""
        self.assertTrue(self.csv_file.exists(), "folds.csv does not exist.")
        df = pd.read_csv(self.csv_file)
        self.assertIn("fold", df.columns)
        self.assertIn("mag", df.columns)
        self.assertIn("grp", df.columns)
        self.assertIn("filename", df.columns)
        self.assertEqual(len(df), 39545)

    def test_dataset_lengths_and_splits(self):
        """2. Verify dataset lengths for train, val, and test splits on Fold 1."""
        train_ds = BreakHisDataset(
            csv_file=self.csv_file,
            root_dir=self.root_dir,
            fold=1,
            group="train",
            val_ratio=0.2,
            seed=42,
        )
        val_ds = BreakHisDataset(
            csv_file=self.csv_file,
            root_dir=self.root_dir,
            fold=1,
            group="val",
            val_ratio=0.2,
            seed=42,
        )
        test_ds = BreakHisDataset(
            csv_file=self.csv_file,
            root_dir=self.root_dir,
            fold=1,
            group="test",
        )

        self.assertGreater(len(train_ds), 0)
        self.assertGreater(len(val_ds), 0)
        self.assertEqual(len(test_ds), 2904)
        self.assertEqual(len(train_ds) + len(val_ds), 5005)

    def test_zero_patient_leakage(self):
        """3. Assert zero patient overlap between train, val, and test sets."""
        train_ds = BreakHisDataset(
            csv_file=self.csv_file,
            root_dir=self.root_dir,
            fold=1,
            group="train",
            val_ratio=0.2,
            seed=42,
        )
        val_ds = BreakHisDataset(
            csv_file=self.csv_file,
            root_dir=self.root_dir,
            fold=1,
            group="val",
            val_ratio=0.2,
            seed=42,
        )
        test_ds = BreakHisDataset(
            csv_file=self.csv_file,
            root_dir=self.root_dir,
            fold=1,
            group="test",
        )

        train_patients = set(train_ds.data["patient"])
        val_patients = set(val_ds.data["patient"])
        test_patients = set(test_ds.data["patient"])

        self.assertEqual(len(train_patients & val_patients), 0, "Train and Val share patients!")
        self.assertEqual(len(train_patients & test_patients), 0, "Train and Test share patients!")
        self.assertEqual(len(val_patients & test_patients), 0, "Val and Test share patients!")

    def test_image_loading_shape_and_dtype(self):
        """4. Verify single item fetching, RGB tensor shape [3, 224, 224], and float32 dtype."""
        train_ds = BreakHisDataset(
            csv_file=self.csv_file,
            root_dir=self.root_dir,
            fold=1,
            group="train",
            transform=train_transform,
        )

        img, label = train_ds[0]

        self.assertIsInstance(img, torch.Tensor)
        self.assertEqual(img.shape, torch.Size([3, 224, 224]))
        self.assertEqual(img.dtype, torch.float32)
        self.assertIn(label, [0, 1])

    def test_class_distribution(self):
        """5. Verify binary label mapping and class distribution computation."""
        test_ds = BreakHisDataset(
            csv_file=self.csv_file,
            root_dir=self.root_dir,
            fold=1,
            group="test",
        )
        dist = test_ds.get_class_distribution()

        self.assertIn("Benign (0)", dist)
        self.assertIn("Malignant (1)", dist)
        self.assertEqual(dist["Total"], 2904)
        self.assertGreater(dist["Benign (0)"], 0)
        self.assertGreater(dist["Malignant (1)"], 0)

    def test_magnification_filtering(self):
        """6. Verify filtering by specific magnification (e.g. 100x)."""
        ds_100x = BreakHisDataset(
            csv_file=self.csv_file,
            root_dir=self.root_dir,
            fold=1,
            group="test",
            magnification=100,
        )
        mags = set(ds_100x.data["mag"])
        self.assertEqual(mags, {100})

    def test_dataloader_factory_smoke_test(self):
        """7. Test get_breakhis_dataloaders factory and batch shapes [B, 3, 224, 224]."""
        train_loader, val_loader, test_loader = get_breakhis_dataloaders(
            csv_file=self.csv_file,
            root_dir=self.root_dir,
            fold=1,
            batch_size=8,
            num_workers=0,
        )

        images, labels = next(iter(train_loader))

        self.assertEqual(images.shape, torch.Size([8, 3, 224, 224]))
        self.assertEqual(labels.shape, torch.Size([8]))
        self.assertEqual(images.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
