"""Download HAM10000 from Kaggle into data/raw/.

Usage: python -m scripts.download_data
Needs a Kaggle token in ~/.kaggle/ (kaggle.json or access_token).
"""
from src.config import RAW_DIR

DATASET = "kmader/skin-cancer-mnist-ham10000"
METADATA = "HAM10000_metadata.csv"


def main():
    if (RAW_DIR / METADATA).exists():
        print(f"Already downloaded: {RAW_DIR}")
        return
    # Imported here because importing kaggle authenticates immediately.
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    api.dataset_download_files(DATASET, path=str(RAW_DIR), unzip=True, quiet=False)
    print(f"Done: {RAW_DIR}")


if __name__ == "__main__":
    main()
