"""
Utility – Remove corrupt / unreadable images from the dataset.
Run this BEFORE split_dataset.py or train.py.

Usage:
    python scripts/clean_images.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image
from config import RAW_DATA_DIR, TRAIN_DIR, VAL_DIR, TEST_DIR

def clean_folder(folder):
    """Remove images that cannot be opened or decoded."""
    removed = 0
    if not os.path.isdir(folder):
        return 0

    for root, dirs, files in os.walk(folder):
        for fname in files:
            fpath = os.path.join(root, fname)
            try:
                with Image.open(fpath) as img:
                    img.verify()
                # Re-open to also catch truncated images
                with Image.open(fpath) as img:
                    img.load()
            except Exception:
                print(f"  [REMOVED] {fpath}")
                os.remove(fpath)
                removed += 1
    return removed

if __name__ == "__main__":
    total = 0
    for folder in [RAW_DATA_DIR, TRAIN_DIR, VAL_DIR, TEST_DIR]:
        print(f"[SCAN] {folder}")
        total += clean_folder(folder)
    print(f"\n[DONE] Removed {total} corrupt images.")
