"""
Central configuration file for the CNN Fruit & Leaf Detection project.
All hyperparameters and paths are defined here.
"""
import os

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DATA_DIR = os.path.join(BASE_DIR, "dataset", "raw")       # Put all unsplit images here
TRAIN_DIR = os.path.join(BASE_DIR, "dataset", "train")
VAL_DIR = os.path.join(BASE_DIR, "dataset", "val")
TEST_DIR = os.path.join(BASE_DIR, "dataset", "test")
MODEL_DIR = os.path.join(BASE_DIR, "models")
LOG_DIR = os.path.join(BASE_DIR, "logs")
UPLOAD_DIR = os.path.join(BASE_DIR, "webapp", "static", "uploads")

# ─── Class Names ──────────────────────────────────────────────────────────────
CLASS_NAMES = [
    "Almond_Fruit", "Almond_Leaf",
    "Cashew_Fruit", "Cashew_Leaf",
    "Guava_Fruit",  "Guava_Leaf",
    "Mango_Fruit",  "Mango_Leaf",
    "Orange_Fruit", "Orange_Leaf",
]

# ─── Image Parameters ────────────────────────────────────────────────────────
IMG_SIZE = (224, 224)
IMG_SHAPE = (224, 224, 3)
BATCH_SIZE = 32

# ─── Training Hyperparameters ────────────────────────────────────────────────
EPOCHS = 50
LEARNING_RATE = 0.0001
FINE_TUNE_EPOCHS = 20          # Additional epochs after unfreezing layers
FINE_TUNE_LR = 1e-5            # Lower LR for fine-tuning
FINE_TUNE_AT_LAYER = 100       # Unfreeze layers after this index in MobileNetV2

# ─── Data Split Ratios (only used by scripts/split_dataset.py) ──────────────
TRAIN_RATIO = 0.75
VAL_RATIO   = 0.15
TEST_RATIO  = 0.10
