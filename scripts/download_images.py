"""
Script 0 – Download images for each class using icrawler (Bing Image Search).

Usage:
    python scripts/download_images.py

Downloads ~150 images per class into dataset/raw/<ClassName>/
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from icrawler.builtin import BingImageCrawler
from config import RAW_DATA_DIR, CLASS_NAMES

# Search queries tailored for each class
SEARCH_QUERIES = {
    "Almond_Fruit":  "almond fruit on tree close up",
    "Almond_Leaf":   "almond tree leaf close up",
    "Cashew_Fruit":  "cashew fruit apple on tree",
    "Cashew_Leaf":   "cashew tree leaf close up green",
    "Guava_Fruit":   "guava fruit close up fresh",
    "Guava_Leaf":    "guava leaf close up green",
    "Mango_Fruit":   "mango fruit close up fresh",
    "Mango_Leaf":    "mango tree leaf close up green",
    "Orange_Fruit":  "orange fruit close up fresh",
    "Orange_Leaf":   "orange tree leaf close up green",
}

MAX_IMAGES_PER_CLASS = 150


def download_all():
    for cls_name in CLASS_NAMES:
        query = SEARCH_QUERIES.get(cls_name, cls_name.replace("_", " "))
        save_dir = os.path.join(RAW_DATA_DIR, cls_name)
        os.makedirs(save_dir, exist_ok=True)

        # Skip if already has enough images
        existing = len([f for f in os.listdir(save_dir)
                       if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))])
        if existing >= MAX_IMAGES_PER_CLASS:
            print(f"[SKIP] {cls_name} already has {existing} images.")
            continue

        print(f"\n{'='*60}")
        print(f"  Downloading: {cls_name}")
        print(f"  Query: \"{query}\"")
        print(f"  Target: {MAX_IMAGES_PER_CLASS} images → {save_dir}")
        print(f"{'='*60}")

        crawler = BingImageCrawler(
            storage={"root_dir": save_dir},
            feeder_threads=2,
            parser_threads=2,
            downloader_threads=4,
        )
        crawler.crawl(
            keyword=query,
            max_num=MAX_IMAGES_PER_CLASS,
            min_size=(100, 100),
            file_idx_offset="auto",
        )

        final_count = len([f for f in os.listdir(save_dir)
                          if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))])
        print(f"[DONE] {cls_name}: {final_count} images downloaded.")

    print(f"\n{'='*60}")
    print("  ALL DOWNLOADS COMPLETE")
    print(f"{'='*60}")

    # Print summary
    for cls_name in CLASS_NAMES:
        folder = os.path.join(RAW_DATA_DIR, cls_name)
        count = len([f for f in os.listdir(folder)
                    if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]) if os.path.exists(folder) else 0
        print(f"  {cls_name}: {count} images")


if __name__ == "__main__":
    download_all()
