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
import matplotlib.pyplot as plt
import numpy as np
import torch

from configs.config import BATCH_SIZE, DATASET_FOLD, SEED
from models.model import AdaptiveDINOv2KAN
from utils.dataset import BreakHisDataset
from utils.transforms import val_transform
from utils.trainer import set_seed
from torch.utils.data import DataLoader
from explainability import compute_spatial_saliency, denormalize_image, overlay_heatmap, generate_sample_explanation

DATASET_DIR = ROOT_DIR / "dataset"
CSV_FILE = DATASET_DIR / "folds.csv"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
OUTPUT_DIR = ROOT_DIR / "outputs" / "improved_model" / "xai"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    set_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    test_ds = BreakHisDataset(
        csv_file=CSV_FILE,
        root_dir=DATASET_DIR,
        fold=DATASET_FOLD,
        group="test",
        magnification="all",
        transform=val_transform,
    )

    model = AdaptiveDINOv2KAN(freeze_backbone=True).to(device)
    chk_path = CHECKPOINT_DIR / "exp2_class_weighted.pth"
    state = torch.load(chk_path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    quadrants = {"TN": None, "TP": None, "FP": None, "FN": None}

    for idx in range(len(test_ds)):
        img, label = test_ds[idx]
        filename = test_ds.data.iloc[idx]["filename"]

        with torch.no_grad():
            img_tensor = img.unsqueeze(0).to(device)
            logits = model(img_tensor)
            pred = torch.argmax(logits, dim=1).item()

        if label == 0 and pred == 0 and quadrants["TN"] is None:
            quadrants["TN"] = {"image": img, "label": 0, "path": filename}
        elif label == 1 and pred == 1 and quadrants["TP"] is None:
            quadrants["TP"] = {"image": img, "label": 1, "path": filename}
        elif label == 0 and pred == 1 and quadrants["FP"] is None:
            quadrants["FP"] = {"image": img, "label": 0, "path": filename}
        elif label == 1 and pred == 0 and quadrants["FN"] is None:
            quadrants["FN"] = {"image": img, "label": 1, "path": filename}

        if all(v is not None for v in quadrants.values()):
            break

    filenames = {
        "TN": "improved_sample_tn_benign.png",
        "TP": "improved_sample_tp_malignant.png",
        "FP": "improved_sample_fp_benign_as_malignant.png",
        "FN": "improved_sample_fn_malignant_as_benign.png",
    }

    report = {}
    for cat, sample in quadrants.items():
        save_file = OUTPUT_DIR / filenames[cat]
        meta = generate_sample_explanation(sample, model, device, save_file, cat)
        report[cat] = meta

    rep_path = OUTPUT_DIR / "improved_xai_report.json"
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"XAI visualizations successfully saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
