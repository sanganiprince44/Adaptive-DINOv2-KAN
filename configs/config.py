import torch

# ==========================================
# Project Configuration
# ==========================================

# Reproducibility & Random Seed
SEED = 42

# Dataset & Folds
DATASET_FOLD = 1            # 1 to 5
MAGNIFICATION = "all"       # "all", 40, 100, 200, 400
VAL_RATIO = 0.2             # Ratio of training patients reserved for validation

# Image & Batch Settings
IMAGE_SIZE = 224
NUM_CLASSES = 2
BATCH_SIZE = 16

# DataLoader Multiprocessing & Memory Transfer Configuration
NUM_WORKERS = 0             # Configurable worker count (0 for safe single-process execution)
IS_MPS = torch.backends.mps.is_available()
PIN_MEMORY = False if IS_MPS else True  # pin_memory is unsupported on Apple Silicon MPS

# DINOv2
MODEL_NAME = "facebook/dinov2-base"

# Layers used for Multi-Scale Feature Fusion
SELECTED_LAYERS = [4, 8, 12]

# Feature Dimension
FEATURE_DIM = 768

# Training Hyperparameters
EPOCHS = 30
LEARNING_RATE = 1e-4