"""Loading HAM10000 metadata and images."""
from pathlib import Path

import pandas as pd

NUM_IMAGES = 10_015
METADATA_FILE = "HAM10000_metadata.csv"


def load_metadata(image_root):
    """The metadata table: one row per image."""
    return pd.read_csv(Path(image_root) / METADATA_FILE)


def build_image_index(image_root, expected=NUM_IMAGES):
    """Map image_id -> path for every .jpg under image_root.

    The Kaggle copy stores the images twice (upper- and lower-case folders), so only
    the first copy of each id is kept. Sorting makes "first" the same on every run.
    """
    index = {}
    for path in sorted(Path(image_root).rglob("*.jpg")):
        index.setdefault(path.stem, path)
    if expected is not None and len(index) != expected:
        raise ValueError(f"Found {len(index)} images under {image_root}, expected {expected}")
    return index
