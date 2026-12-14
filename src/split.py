"""Leak-free train/val/test split: split lesions first, then map images to them."""
from sklearn.model_selection import train_test_split

from src.config import CLASS_TO_IDX

RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


def lesion_table(meta):
    """One row per lesion with its diagnosis."""
    if (meta.groupby("lesion_id")["dx"].nunique() > 1).any():
        raise ValueError("A lesion has more than one diagnosis")
    return meta[["lesion_id", "dx"]].drop_duplicates().sort_values("lesion_id")


def make_splits(meta, seed=42, ratios=RATIOS):
    """Return {"train": df, "val": df, "test": df} of image rows, with a `label` column."""
    lesions = lesion_table(meta)
    holdout_share = ratios["val"] + ratios["test"]
    train, holdout = train_test_split(
        lesions, test_size=holdout_share, stratify=lesions["dx"], random_state=seed
    )
    val, test = train_test_split(
        holdout, test_size=ratios["test"] / holdout_share, stratify=holdout["dx"], random_state=seed
    )
    meta = meta.assign(label=meta["dx"].map(CLASS_TO_IDX))
    return {
        name: meta[meta["lesion_id"].isin(part["lesion_id"])].sort_values("image_id")
        for name, part in {"train": train, "val": val, "test": test}.items()
    }
