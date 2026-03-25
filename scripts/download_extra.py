"""
Script 0b – Download MORE images for classes that are under-represented.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from icrawler.builtin import BingImageCrawler
from config import RAW_DATA_DIR

# Extra queries for classes that need more images
EXTRA_QUERIES = {
    "Orange_Fruit": [
        "fresh orange citrus fruit",
        "orange fruit isolated",
        "orange fruit on tree branch",
    ],
    "Guava_Leaf": [
        "guava leaves herbal",
        "fresh guava leaf plant",
    ],
    "Cashew_Leaf": [
        "cashew nut tree leaves",
        "anacardium occidentale leaf",
    ],
    "Almond_Leaf": [
        "prunus dulcis leaf",
        "almond leaves branch close up",
    ],
}

def download_extra():
    for cls_name, queries in EXTRA_QUERIES.items():
        save_dir = os.path.join(RAW_DATA_DIR, cls_name)
        os.makedirs(save_dir, exist_ok=True)
        
        for query in queries:
            print(f"\n[EXTRA] {cls_name}: \"{query}\"")
            crawler = BingImageCrawler(
                storage={"root_dir": save_dir},
                feeder_threads=2,
                parser_threads=2,
                downloader_threads=4,
            )
            crawler.crawl(
                keyword=query,
                max_num=80,
                min_size=(100, 100),
                file_idx_offset="auto",
            )

        count = len([f for f in os.listdir(save_dir)
                    if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))])
        print(f"[TOTAL] {cls_name}: {count} images")

if __name__ == "__main__":
    download_extra()
