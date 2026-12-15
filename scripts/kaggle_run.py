"""Start notebooks/kaggle_train.ipynb on a Kaggle GPU, as a private notebook.

Usage: python -m scripts.kaggle_run --smoke     # short setup test
       python -m scripts.kaggle_run             # full training of experiments A and B
The notebook clones the code from GitHub, so push your changes first.
Check progress:  kaggle kernels status <user>/<slug>
Fetch results:   kaggle kernels output <user>/<slug> -p kaggle_output
"""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import nbformat

from src.config import ROOT

NOTEBOOK = ROOT / "notebooks" / "kaggle_train.ipynb"
DATASET = "kmader/skin-cancer-mnist-ham10000"


def build_kernel(folder, user, smoke, ref):
    """Write the notebook (with its settings filled in) and Kaggle's metadata file."""
    slug = "skin-cancer-smoke" if smoke else "skin-cancer-train"
    nb = nbformat.read(NOTEBOOK, as_version=4)
    cell = next(c for c in nb.cells if "parameters" in c.metadata.get("tags", []))
    cell.source = f"SMOKE = {smoke}\nREF = {ref!r}"
    nbformat.write(nb, folder / NOTEBOOK.name)
    metadata = {
        "id": f"{user}/{slug}",
        "title": slug,
        "code_file": NOTEBOOK.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,  # for git clone and the pretrained weights
        "dataset_sources": [DATASET],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))
    return metadata["id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--ref", default="main", help="git branch or commit to train")
    args = parser.parse_args()

    # Imported here because importing kaggle authenticates immediately.
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    user = api.get_config_value("username")
    with tempfile.TemporaryDirectory() as tmp:
        kernel = build_kernel(Path(tmp), user, args.smoke, args.ref)
        # T4: current PyTorch builds no longer support the older P100.
        subprocess.run(["kaggle", "kernels", "push", "-p", tmp, "--accelerator", "NvidiaTeslaT4"], check=True)
    print(f"Started {kernel}. Status: kaggle kernels status {kernel}")


if __name__ == "__main__":
    main()
