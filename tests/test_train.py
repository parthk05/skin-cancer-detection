import pandas as pd
import pytest
import torch
from PIL import Image

from src.config import ROOT, load_config
from src.model import build_model
from src.train import compute_class_weights, fit, make_scheduler


def test_class_weights_favour_rare_classes():
    labels = [0] * 10 + [1] * 2 + [2, 3, 4, 5, 6] * 5
    weights = compute_class_weights(labels)
    assert weights.sum().item() == pytest.approx(7)
    assert weights[1] == weights.max() and weights[0] == weights.min()
    assert (weights[1] / weights[0]).item() == pytest.approx(5)


def test_class_weights_need_every_class():
    with pytest.raises(ValueError):
        compute_class_weights([0, 1, 2])


def test_scheduler_warms_up_then_decays():
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    scheduler = make_scheduler(optimizer, warmup_steps=5, total_steps=20)
    lrs = []
    for _ in range(20):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert lrs[0] == pytest.approx(0.2) and max(lrs) == pytest.approx(1.0)
    assert lrs[4] < lrs[5] + 1e-9 and lrs[-1] < 0.05


def test_model_has_seven_outputs():
    model = build_model(pretrained=False).eval()
    assert model(torch.zeros(2, 3, 224, 224)).shape == (2, 7)
    head = model.get_classifier()
    assert head.weight.std() < 0.05 and head.bias.abs().max() == 0


@pytest.mark.parametrize("env", ["local", "kaggle"])
def test_experiments_differ_only_in_class_weights(env):
    a = load_config(ROOT / "configs" / env / "baseline.yaml")
    b = load_config(ROOT / "configs" / env / "weighted.yaml")
    assert {key for key in a.keys() | b.keys() if a.get(key) != b.get(key)} == {"class_weights", "run_name"}


def test_training_saves_and_resumes(tmp_path):
    for n, split in enumerate(("train", "val", "test")):
        ids = [f"ISIC_{n}{i}" for i in range(7)]
        for image_id in ids:
            Image.effect_noise((80, 64), 60).convert("RGB").save(tmp_path / f"{image_id}.jpg")
        pd.DataFrame({"image_id": ids, "label": range(7)}).to_csv(tmp_path / f"{split}.csv", index=False)
    cfg = {
        **load_config(ROOT / "configs" / "local" / "weighted.yaml"),
        "image_root": str(tmp_path), "num_images": 21, "output_dir": str(tmp_path / "runs"),
        "img_size": 64, "batch_size": 4, "pretrained": False, "epochs": 1,
    }
    run_dir = fit(cfg, splits_dir=tmp_path)
    assert {p.name for p in run_dir.iterdir()} == {"config.yaml", "history.csv", "best.pt", "last.pt"}
    with pytest.raises(SystemExit):  # never silently overwrite a finished run
        fit(cfg, splits_dir=tmp_path)
    fit({**cfg, "epochs": 2}, resume=True, splits_dir=tmp_path)
    assert pd.read_csv(run_dir / "history.csv")["epoch"].tolist() == [1, 2]
