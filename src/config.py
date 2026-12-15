"""Project-wide constants and the YAML config loader."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SPLITS_DIR = DATA_DIR / "splits"
RUNS_DIR = ROOT / "runs"

# Label index = position in this list. Never reorder: saved models depend on it.
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASSES)}

# Readable names for the demo and the README (same order as CLASSES).
FULL_NAMES = {
    "akiec": "Actinic keratosis / intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesion",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevus (common mole)",
    "vasc": "Vascular lesion",
}


def load_config(path):
    """Read a YAML config. `extends: <file>` pulls in a base config first.

    The `extends` path is relative to the file that names it. Keys in the child win.
    """
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = cfg.pop("extends", None)
    if parent is None:
        return cfg
    return {**load_config(path.parent / parent), **cfg}
