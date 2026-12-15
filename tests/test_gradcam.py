import numpy as np
import pytest
from PIL import Image

from src.gradcam import explain, view_for_model
from src.model import build_model


@pytest.fixture(scope="module")
def model():
    return build_model(pretrained=False).eval()


@pytest.fixture
def image():
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 255, (300, 400, 3), dtype=np.uint8))


def test_explain_shapes_and_probabilities(model, image):
    overlay, probs, heatmap = explain(model, image)
    assert overlay.shape == (224, 224, 3) and overlay.dtype == np.uint8
    assert heatmap.shape == (224, 224) and 0.0 <= heatmap.min() and heatmap.max() <= 1.0
    assert probs.shape == (7,) and abs(probs.sum() - 1) < 1e-5


def test_target_class_changes_the_heatmap_not_the_probabilities(model, image):
    _, probs_a, heat_a = explain(model, image, target_class=0)
    _, probs_b, heat_b = explain(model, image, target_class=4)
    np.testing.assert_allclose(probs_a, probs_b, atol=1e-6)
    assert not np.allclose(heat_a, heat_b)


def test_explain_leaves_model_in_eval_mode_and_works_twice(model, image):
    explain(model, image)
    assert not model.training
    explain(model, image)  # hooks were released, so a second call still works


def test_view_matches_model_input_size(image):
    assert view_for_model(image).size == (224, 224)
