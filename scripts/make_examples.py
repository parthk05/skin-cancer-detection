"""Copy one random TEST image per class into app/examples/ for the demo's example buttons.

Usage: python -m scripts.make_examples
The examples are only displayed; no model or threshold was chosen with them.
"""
import shutil

import pandas as pd

from src.config import CLASSES, ROOT, SPLITS_DIR
from src.data import build_image_index

OUT = ROOT / "app" / "examples"


def main(seed=42):
    index = build_image_index(ROOT / "data" / "raw")
    test = pd.read_csv(SPLITS_DIR / "test.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(CLASSES):
        row = test[test["label"] == i].sample(1, random_state=seed).iloc[0]
        shutil.copy(index[row["image_id"]], OUT / f"{name}_{row['image_id']}.jpg")
        print(name, row["image_id"])


if __name__ == "__main__":
    main()
