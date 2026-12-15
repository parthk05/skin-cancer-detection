import numpy as np

from src.config import CLASSES
from src.evaluate import compute_metrics


def one_hot_probs(y_pred):
    probs = np.full((len(y_pred), len(CLASSES)), 0.01)
    probs[np.arange(len(y_pred)), y_pred] = 0.94
    return probs


def test_perfect_predictions():
    y = [0, 1, 2, 3, 4, 5, 6, 5, 5]
    m = compute_metrics(y, y, one_hot_probs(y))
    assert m["accuracy"] == m["balanced_accuracy"] == m["macro_f1"] == m["mel_recall"] == 1.0
    assert m["roc_auc"]["macro"] == 1.0


def test_always_nv_has_high_accuracy_but_low_balanced_accuracy():
    """The reason accuracy is not the headline metric."""
    nv = CLASSES.index("nv")
    y_true = [nv] * 90 + [CLASSES.index("mel")] * 10
    y_pred = [nv] * 100
    m = compute_metrics(y_true, y_pred, one_hot_probs(y_pred))
    assert m["accuracy"] == 0.9
    assert m["mel_recall"] == 0.0
    assert abs(m["balanced_accuracy"] - 0.5) < 1e-9  # mean recall over the 2 classes present: (1 + 0) / 2


def test_confusion_matrix_rows_are_true_classes():
    mel, nv = CLASSES.index("mel"), CLASSES.index("nv")
    m = compute_metrics([mel, mel, nv], [nv, mel, nv], one_hot_probs([nv, mel, nv]))
    cm = np.array(m["confusion_matrix"])
    assert cm[mel, nv] == 1 and cm[mel, mel] == 1 and cm[nv, nv] == 1 and cm.sum() == 3


def test_mel_threshold_reaches_target_recall_and_changes_predictions():
    from src.evaluate import MEL, apply_mel_threshold, pick_mel_threshold

    rng = np.random.default_rng(0)
    y_true = np.array([MEL] * 50 + [CLASSES.index("nv")] * 50)
    probs = rng.dirichlet(np.ones(7), size=100)
    probs[:50, MEL] += 0.5  # melanomas get higher p(mel) on average
    probs /= probs.sum(axis=1, keepdims=True)

    t = pick_mel_threshold(y_true, probs, target_recall=0.8)
    pred = apply_mel_threshold(probs, t)
    recall = (pred[y_true == MEL] == MEL).mean()
    assert recall >= 0.8
    # the next-higher threshold would miss the target, so t is the highest that works
    assert (apply_mel_threshold(probs, np.nextafter(t, 1))[y_true == MEL] == MEL).mean() < 0.8
    # below the threshold the prediction is never mel
    assert not (pred[probs[:, MEL] < t] == MEL).any()
