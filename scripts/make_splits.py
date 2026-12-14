"""Write data/splits/{train,val,test}.csv.

Usage: python -m scripts.make_splits [--force]
The CSVs are committed to git. Regenerating them after training makes runs incomparable,
so existing files are only overwritten with --force.
"""
import argparse

import pandas as pd

from src.config import CLASSES, RAW_DIR, SPLITS_DIR
from src.data import load_metadata
from src.split import make_splits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="overwrite existing splits")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    paths = {name: SPLITS_DIR / f"{name}.csv" for name in ("train", "val", "test")}
    if not args.force and any(p.exists() for p in paths.values()):
        raise SystemExit(f"Splits already exist in {SPLITS_DIR}. Use --force to overwrite.")

    splits = make_splits(load_metadata(RAW_DIR), seed=args.seed)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in splits.items():
        df.to_csv(paths[name], index=False, lineterminator="\n")

    for title, count in (("Images", "size"), ("Lesions", "nunique")):
        table = pd.DataFrame(
            {name: df.groupby("dx")["lesion_id"].agg(count) for name, df in splits.items()}
        ).reindex(CLASSES)
        table.loc["TOTAL"] = table.sum()
        print(f"\n{title} per split\n{table.to_string()}")


if __name__ == "__main__":
    main()
