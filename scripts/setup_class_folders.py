"""
Utility script to create empty class folders inside dataset/raw/.

Run once to set up the folder structure, then fill them with images.

Usage:
    python scripts/setup_class_folders.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import RAW_DATA_DIR, CLASS_NAMES


def setup():
    for cls in CLASS_NAMES:
        folder = os.path.join(RAW_DATA_DIR, cls)
        os.makedirs(folder, exist_ok=True)
        print(f"  ✔ {folder}")

    print(f"\n[DONE] Created {len(CLASS_NAMES)} class folders inside {RAW_DATA_DIR}")
    print("  ➜ Now add your images to each folder and run: python scripts/split_dataset.py")


if __name__ == "__main__":
    setup()
