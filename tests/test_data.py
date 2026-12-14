import pytest

from src.config import CLASSES, RAW_DIR
from src.data import METADATA_FILE, build_image_index, load_metadata


def test_index_ignores_duplicate_copies(tmp_path):
    for folder in ("part_1", "copy_of_part_1"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "ISIC_1.jpg").touch()
    assert list(build_image_index(tmp_path, expected=1)) == ["ISIC_1"]


def test_index_fails_on_missing_images(tmp_path):
    with pytest.raises(ValueError):
        build_image_index(tmp_path, expected=1)


@pytest.mark.skipif(not (RAW_DIR / METADATA_FILE).exists(), reason="dataset not downloaded")
def test_real_dataset_is_complete():
    meta = load_metadata(RAW_DIR)
    index = build_image_index(RAW_DIR)
    assert meta["image_id"].is_unique
    assert set(meta["image_id"]) == set(index)
    assert sorted(meta["dx"].unique()) == CLASSES
