"""Cache smaller copies of the images (short side 256 px) so loading is faster.

Usage: python -m scripts.preprocess [--src data/raw] [--dst data/processed]
Files that already exist are skipped.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image
from torchvision import transforms as T
from tqdm import tqdm

from src.config import DATA_DIR, RAW_DIR
from src.data import NUM_IMAGES, build_image_index

# Same resize operation as the val/test transform, so cached and original images match.
resize = T.Resize(256)


def shrink(src, dst):
    if dst.exists():
        return
    with Image.open(src) as image:
        small = resize(image.convert("RGB"))
    tmp = dst.with_suffix(".tmp")
    small.save(tmp, format="JPEG", quality=95)
    tmp.replace(dst)  # an interrupted run never leaves a half-written .jpg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=RAW_DIR)
    parser.add_argument("--dst", type=Path, default=DATA_DIR / "processed")
    args = parser.parse_args()

    index = build_image_index(args.src)
    args.dst.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor() as pool:
        jobs = pool.map(lambda item: shrink(item[1], args.dst / f"{item[0]}.jpg"), index.items())
        list(tqdm(jobs, total=len(index)))
    build_image_index(args.dst, expected=NUM_IMAGES)
    print(f"Done: {args.dst}")


if __name__ == "__main__":
    main()
