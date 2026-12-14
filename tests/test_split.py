"""Guards on the committed split CSVs. They need no images, so they also run on Kaggle."""
import pandas as pd
import pytest

from src.config import CLASS_TO_IDX, CLASSES, SPLITS_DIR
from src.data import NUM_IMAGES
from src.split import make_splits

NAMES = ("train", "val", "test")


@pytest.fixture(scope="module")
def splits():
    return {name: pd.read_csv(SPLITS_DIR / f"{name}.csv") for name in NAMES}


@pytest.mark.parametrize("column", ["lesion_id", "image_id"])
def test_no_overlap(splits, column):
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not set(splits[a][column]) & set(splits[b][column]), f"{column} in {a} and {b}"


def test_every_image_used_once(splits):
    ids = pd.concat(splits.values())["image_id"]
    assert len(ids) == ids.nunique() == NUM_IMAGES


def test_class_mix_is_similar(splits):
    overall = pd.concat(splits.values())["dx"].value_counts(normalize=True)
    for name, df in splits.items():
        share = df["dx"].value_counts(normalize=True)
        assert sorted(share.index) == CLASSES, f"{name} is missing a class"
        assert (share - overall).abs().max() < 0.02, f"{name} class mix differs"


def test_labels_match_diagnosis(splits):
    for df in splits.values():
        assert (df["label"] == df["dx"].map(CLASS_TO_IDX)).all()


def test_split_function_keeps_lesions_together():
    meta = pd.DataFrame(
        [(f"L{c}{i}", f"I{c}{i}{j}", c) for c in CLASSES for i in range(20) for j in range(2)],
        columns=["lesion_id", "image_id", "dx"],
    )
    parts = make_splits(meta)
    assert sum(len(p) for p in parts.values()) == len(meta)
    assert sum(p["lesion_id"].nunique() for p in parts.values()) == meta["lesion_id"].nunique()
