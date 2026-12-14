"""Loading HAM10000 metadata and images."""
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from src.config import ROOT, SPLITS_DIR

# The backbone was pretrained on ImageNet, so inputs are scaled the same way.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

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


def get_transforms(split, img_size=224):
    """Random augmentation for "train"; a fixed resize + centre crop for "val" and "test"."""
    normalize = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if split == "train":
        return T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(20),
            T.ColorJitter(brightness=0.2, contrast=0.2),  # no hue: colour is diagnostic
            *normalize,
        ])
    if split in ("val", "test"):
        return T.Compose([T.Resize(round(img_size * 256 / 224)), T.CenterCrop(img_size), *normalize])
    raise ValueError(f"Unknown split: {split}")


class HAM10000Dataset(Dataset):
    """Rows of a split table (needs `path` and `label` columns) -> (image tensor, label)."""

    def __init__(self, df, transform):
        self.paths = df["path"].tolist()
        self.labels = df["label"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as image:
            return self.transform(image.convert("RGB")), self.labels[i]


def load_split(split, index, subset=None, seed=42, splits_dir=SPLITS_DIR):
    """One committed split CSV with a `path` column. `subset` keeps N random rows for debugging."""
    df = pd.read_csv(Path(splits_dir) / f"{split}.csv")
    if subset:
        df = df.sample(min(subset, len(df)), random_state=seed)
    df = df.assign(path=df["image_id"].map(index))
    if df["path"].isna().any():
        raise ValueError(f"{df['path'].isna().sum()} images of the {split} split were not found")
    return df.reset_index(drop=True)


def make_loaders(cfg, splits_dir=SPLITS_DIR):
    """{"train": DataLoader, "val": ..., "test": ...} from a config dict.

    Needs `image_root`; optional: img_size, batch_size, num_workers, subset, seed.
    """
    # Relative paths are taken from the repo root; absolute ones (Kaggle) are kept.
    index = build_image_index(ROOT / cfg["image_root"], expected=cfg.get("num_images", NUM_IMAGES))
    workers = cfg.get("num_workers", 0)
    loaders = {}
    for split in ("train", "val", "test"):
        df = load_split(split, index, cfg.get("subset"), cfg.get("seed", 42), splits_dir)
        loaders[split] = DataLoader(
            HAM10000Dataset(df, get_transforms(split, cfg.get("img_size", 224))),
            batch_size=cfg.get("batch_size", 32),
            shuffle=split == "train",
            num_workers=workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=workers > 0,
        )
    return loaders
