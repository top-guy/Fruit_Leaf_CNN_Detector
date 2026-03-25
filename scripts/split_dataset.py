"""
Script 1 – Split raw dataset into train / val / test folders.

Usage:
  1. Place your images inside  dataset/raw/<ClassName>/  (one folder per class).
     Example:
       dataset/raw/Mango_Fruit/img001.jpg
       dataset/raw/Mango_Leaf/img001.jpg
       ...
  2. Run this script:
       python scripts/split_dataset.py

  The script will populate dataset/train, dataset/val, and dataset/test.
"""

import sys, os

# Allow imports from the project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import splitfolders
from config import RAW_DATA_DIR, BASE_DIR, TRAIN_RATIO, VAL_RATIO, TEST_RATIO

OUTPUT_DIR = os.path.join(BASE_DIR, "dataset")

def split():
    if not os.path.isdir(RAW_DATA_DIR):
        print(f"[ERROR] Raw data directory not found: {RAW_DATA_DIR}")
        print("  ➜ Create it and add one sub-folder per class with images inside.")
        return

    classes = [d for d in os.listdir(RAW_DATA_DIR)
               if os.path.isdir(os.path.join(RAW_DATA_DIR, d))]

    if len(classes) == 0:
        print(f"[ERROR] No class folders found inside {RAW_DATA_DIR}")
        return

    print(f"[INFO] Found {len(classes)} classes: {classes}")
    print(f"[INFO] Splitting with ratios  train={TRAIN_RATIO}  val={VAL_RATIO}  test={TEST_RATIO}")

    splitfolders.ratio(
        RAW_DATA_DIR,
        output=OUTPUT_DIR,
        seed=42,
        ratio=(TRAIN_RATIO, VAL_RATIO, TEST_RATIO),
        group_prefix=None,
    )
    print("[DONE] Dataset split complete.")

if __name__ == "__main__":
    split()
