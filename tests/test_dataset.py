"""Dataset and transform checks on tiny fake images, so they run without the real data."""
import pandas as pd
import pytest
import torch
from PIL import Image

from src.config import SPLITS_DIR
from src.data import HAM10000Dataset, get_transforms, load_split, make_loaders


@pytest.fixture
def fake_data(tmp_path):
    """Three 600x450 images per split, plus matching split CSVs."""
    images = tmp_path / "images"
    images.mkdir()
    for n, split in enumerate(("train", "val", "test")):
        ids = [f"ISIC_{n}{i}" for i in range(3)]
        for image_id in ids:
            Image.new("RGB", (600, 450), (200, 120, 100)).save(images / f"{image_id}.jpg")
        pd.DataFrame({"image_id": ids, "label": [0, 4, 6]}).to_csv(
            tmp_path / f"{split}.csv", index=False
        )
    return tmp_path


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_item_shape_and_label(tmp_path, split):
    Image.new("L", (600, 450)).save(tmp_path / "x.jpg")  # greyscale must become 3 channels
    ds = HAM10000Dataset(pd.DataFrame({"path": [tmp_path / "x.jpg"], "label": [4]}), get_transforms(split))
    image, label = ds[0]
    assert image.shape == (3, 224, 224)
    assert label == 4


def test_only_train_is_random():
    image = Image.effect_noise((600, 450), 60).convert("RGB")
    assert torch.equal(get_transforms("val")(image), get_transforms("val")(image))
    assert not torch.equal(get_transforms("train")(image), get_transforms("train")(image))


def test_batches_and_subset(fake_data):
    cfg = {"image_root": str(fake_data / "images"), "num_images": 9, "batch_size": 2, "subset": 2}
    loaders = make_loaders(cfg, splits_dir=fake_data)
    images, labels = next(iter(loaders["train"]))
    assert images.shape == (2, 3, 224, 224)
    assert labels.shape == (2,) and set(labels.tolist()) <= set(range(7))
    assert len(loaders["val"].dataset) == 2


def test_missing_image_is_reported():
    with pytest.raises(ValueError, match="not found"):
        load_split("val", index={}, splits_dir=SPLITS_DIR)
