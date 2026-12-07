import unittest
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from configs.config import BATCH_SIZE, DATASET_FOLD, SEED
from models.model import AdaptiveDINOv2KAN
from utils.dataset import BreakHisDataset
from utils.transforms import train_transform, val_transform
from utils.trainer import ModelTrainer, set_seed


class TestTrainingPipelineSmoke(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        set_seed(SEED)
        cls.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        cls.root_dir = Path(__file__).resolve().parent / "dataset"
        cls.csv_file = cls.root_dir / "folds.csv"
        cls.checkpoint_dir = Path(__file__).resolve().parent / "checkpoints"

        # Create 32-sample subset for fast smoke test execution
        train_full = BreakHisDataset(
            csv_file=cls.csv_file,
            root_dir=cls.root_dir,
            fold=1,
            group="train",
            val_ratio=0.2,
            seed=SEED,
            transform=train_transform,
        )
        val_full = BreakHisDataset(
            csv_file=cls.csv_file,
            root_dir=cls.root_dir,
            fold=1,
            group="val",
            val_ratio=0.2,
            seed=SEED,
            transform=val_transform,
        )

        cls.train_subset = Subset(train_full, list(range(32)))
        cls.val_subset = Subset(val_full, list(range(16)))

        cls.train_loader = DataLoader(cls.train_subset, batch_size=8, shuffle=False)
        cls.val_loader = DataLoader(cls.val_subset, batch_size=8, shuffle=False)

    def test_smoke_training_step_and_checkpointing(self):
        """Run 1-epoch smoke test: train epoch, evaluate, checkpoint save, checkpoint load."""
        model = AdaptiveDINOv2KAN(freeze_backbone=True).to(self.device)

        trainer = ModelTrainer(
            model=model,
            train_loader=self.train_loader,
            val_loader=self.val_loader,
            device=self.device,
            checkpoint_dir=self.checkpoint_dir,
        )

        # 1. Train 1 epoch
        train_metrics = trainer.train_epoch()
        self.assertIn("loss", train_metrics)
        self.assertIn("accuracy", train_metrics)
        self.assertFalse(torch.isnan(torch.tensor(train_metrics["loss"])).item())

        # 2. Evaluate
        val_metrics = trainer.evaluate()
        self.assertIn("loss", val_metrics)
        self.assertIn("accuracy", val_metrics)
        self.assertIn("f1_score", val_metrics)
        self.assertFalse(torch.isnan(torch.tensor(val_metrics["loss"])).item())

        # 3. Checkpoint Save
        save_path = trainer.save_checkpoint(filename="smoke_test_best.pth", epoch=1, best_metric=val_metrics["f1_score"])
        self.assertTrue(Path(save_path).exists())

        # 4. Checkpoint Load
        new_model = AdaptiveDINOv2KAN(freeze_backbone=True).to(self.device)
        new_trainer = ModelTrainer(
            model=new_model,
            train_loader=self.train_loader,
            val_loader=self.val_loader,
            device=self.device,
            checkpoint_dir=self.checkpoint_dir,
        )
        loaded_state = new_trainer.load_checkpoint(filename="smoke_test_best.pth")
        self.assertEqual(loaded_state["epoch"], 1)

        # Confirm model produces identical outputs after loading state dict
        with torch.no_grad():
            img, _ = next(iter(self.val_loader))
            img = img.to(self.device)
            out_orig = model(img)
            out_loaded = new_model(img)
            self.assertTrue(torch.allclose(out_orig, out_loaded, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
