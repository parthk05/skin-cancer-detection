import numpy as np
import pytest
from PIL import Image

from app.app import build_demo, make_predict
from src.config import CLASSES, FULL_NAMES
from src.model import build_model


@pytest.fixture(scope="module")
def model():
    return build_model(pretrained=False).eval()


def test_predict_returns_a_full_named_distribution_and_an_overlay(model):
    image = Image.fromarray(np.random.default_rng(0).integers(0, 255, (300, 400, 3), dtype=np.uint8))
    labels, overlay = make_predict(model)(image)
    assert len(labels) == len(CLASSES)
    assert abs(sum(labels.values()) - 1) < 1e-4
    assert all(any(full in key for key in labels) for full in FULL_NAMES.values())
    assert overlay.shape == (224, 224, 3)


def test_demo_builds_and_every_class_has_a_readable_name(model):
    assert set(FULL_NAMES) == set(CLASSES)
    build_demo(model)  # constructing the UI must not fail
