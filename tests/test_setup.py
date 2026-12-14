import torch

from src.config import CLASS_TO_IDX, CLASSES, load_config
from src.utils import seed_everything


def test_label_mapping():
    assert CLASSES == sorted(CLASSES)
    assert len(CLASSES) == 7
    assert CLASS_TO_IDX["mel"] == 4


def test_config_extends(tmp_path):
    (tmp_path / "base.yaml").write_text("seed: 42\nbatch_size: 32\n")
    (tmp_path / "local").mkdir()
    child = tmp_path / "local" / "x.yaml"
    child.write_text("extends: ../base.yaml\nbatch_size: 8\n")
    assert load_config(child) == {"seed": 42, "batch_size": 8}


def test_seeding_is_repeatable():
    seed_everything(42)
    first = torch.rand(3)
    seed_everything(42)
    assert torch.equal(first, torch.rand(3))
