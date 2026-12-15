"""Score a trained run on one split.

Usage: python -m src.evaluate --run runs/exp_b_weighted --split val
Writes next to best.pt: preds_<split>.csv, metrics_<split>.json, confusion_<split>.png.
The test split is for the final numbers only (see CLAUDE.md), so an existing
metrics_test.json is never overwritten without --force.
"""
import argparse
import json

import numpy as np
import pandas as pd
import seaborn as sns
import torch
from matplotlib.figure import Figure  # no pyplot: importing this module must not change the backend
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader

from src.config import CLASS_TO_IDX, CLASSES, ROOT, load_config
from src.data import HAM10000Dataset, build_image_index, get_transforms, load_split
from src.model import build_model
from src.train import evaluate_epoch
from src.utils import get_device

LOCAL_ENV = "configs/local/eval.yaml"


def compute_metrics(y_true, y_pred, probs):
    """All headline numbers for one split. `probs` is (n, 7) in CLASSES order."""
    y_true, y_pred, probs = np.asarray(y_true), np.asarray(y_pred), np.asarray(probs)
    labels = list(range(len(CLASSES)))
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=CLASSES, output_dict=True, zero_division=0
    )
    # One-vs-rest AUC: "is it class k or not", scored on the probability of k.
    auc = {}
    for k, name in enumerate(CLASSES):
        positives = y_true == k
        auc[name] = float(roc_auc_score(positives, probs[:, k])) if 0 < positives.sum() < len(y_true) else None
    valid = [v for v in auc.values() if v is not None]
    return {
        "n_images": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "mel_recall": float(report["mel"]["recall"]),
        "per_class": {c: {k: float(v) for k, v in report[c].items()} for c in CLASSES},
        "roc_auc": {**auc, "macro": float(np.mean(valid)) if valid else None},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


MEL = CLASS_TO_IDX["mel"]


def apply_mel_threshold(probs, threshold):
    """Predict mel when p(mel) >= threshold; otherwise the most likely of the other classes."""
    probs = np.asarray(probs)
    others = probs.copy()
    others[:, MEL] = -1.0
    return np.where(probs[:, MEL] >= threshold, MEL, others.argmax(axis=1))


def pick_mel_threshold(y_true, probs, target_recall=0.80):
    """The highest threshold that still catches `target_recall` of the real melanomas.

    Highest = fewest false alarms among thresholds that reach the target. Pick it on val only.
    """
    mel_probs = np.sort(np.asarray(probs)[np.asarray(y_true) == MEL, MEL])[::-1]  # real melanomas, most confident first
    needed = int(np.ceil(target_recall * len(mel_probs)))
    return float(mel_probs[needed - 1])


def plot_confusion(matrix, path, title):
    """Counts (left) and row-normalised (right): each row then shows where that true class goes."""
    matrix = np.asarray(matrix)
    rows = matrix / matrix.sum(axis=1, keepdims=True).clip(min=1)
    fig = Figure(figsize=(13, 5))
    axes = fig.subplots(1, 2)
    for ax, data, fmt, sub in ((axes[0], matrix, "d", "counts"), (axes[1], rows, ".2f", "row-normalised (= recall on the diagonal)")):
        sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues", cbar=False, ax=ax, xticklabels=CLASSES, yticklabels=CLASSES)
        ax.set(xlabel="predicted", ylabel="true", title=f"{title}: {sub}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def load_model(checkpoint, device):
    """Rebuild the architecture and load the saved weights."""
    ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
    if ckpt["classes"] != CLASSES:
        raise SystemExit(f"Checkpoint class order {ckpt['classes']} differs from {CLASSES}")
    cfg = ckpt["config"]
    model = build_model(cfg["model"], pretrained=False, drop_rate=cfg["drop_rate"]).to(device)
    model.load_state_dict(ckpt["model"])
    return model, cfg, ckpt["epoch"] + 1


def evaluate_run(run_dir, split, env_config=LOCAL_ENV, force=False):
    run_dir = ROOT / run_dir
    metrics_path = run_dir / f"metrics_{split}.json"
    if split == "test" and metrics_path.exists() and not force:
        raise SystemExit(f"{metrics_path} exists. The test set is scored once; use --force only if you must.")

    device = get_device()
    model, cfg, epoch = load_model(run_dir / "best.pt", device)
    env = load_config(ROOT / env_config)  # this machine's image folder, not Kaggle's
    index = build_image_index(ROOT / env["image_root"])
    df = load_split(split, index)  # only the requested split is ever loaded
    loader = DataLoader(
        HAM10000Dataset(df, get_transforms(split, cfg["img_size"])),
        batch_size=env.get("batch_size", 32), shuffle=False, num_workers=env.get("num_workers", 0),
    )
    out = evaluate_epoch(model, loader, nn.CrossEntropyLoss(), device)  # loss is unused here

    probs = out["probs"].numpy()
    preds = pd.DataFrame({"image_id": df["image_id"], "y_true": out["y_true"], "y_pred": out["y_pred"]})
    preds[[f"p_{c}" for c in CLASSES]] = probs
    preds.to_csv(run_dir / f"preds_{split}.csv", index=False)

    metrics = {"run": cfg["run_name"], "split": split, "checkpoint_epoch": epoch,
               **compute_metrics(out["y_true"], out["y_pred"], probs)}
    threshold_file = run_dir / "mel_threshold.json"  # written from val by the results notebook (step 6.5)
    if threshold_file.exists():
        t = json.loads(threshold_file.read_text())["threshold"]
        op = compute_metrics(out["y_true"], apply_mel_threshold(probs, t), probs)
        metrics["mel_operating_point"] = {
            "threshold": t, "chosen_on": "val", "accuracy": op["accuracy"], "balanced_accuracy": op["balanced_accuracy"],
            "macro_f1": op["macro_f1"], "mel_recall": op["mel_recall"], "mel_precision": op["per_class"]["mel"]["precision"],
        }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    plot_confusion(metrics["confusion_matrix"], run_dir / f"confusion_{split}.png", f"{cfg['run_name']} ({split})")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="run folder, e.g. runs/exp_b_weighted")
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--env-config", default=LOCAL_ENV, help="config that sets image_root for this machine")
    parser.add_argument("--force", action="store_true", help="overwrite an existing test result")
    args = parser.parse_args()
    m = evaluate_run(args.run, args.split, args.env_config, args.force)
    print(f"{m['run']} on {m['split']} (best.pt from epoch {m['checkpoint_epoch']}, {m['n_images']} images)")
    print(f"  accuracy {m['accuracy']:.3f}  balanced acc {m['balanced_accuracy']:.3f}  "
          f"macro-F1 {m['macro_f1']:.3f}  mel recall {m['mel_recall']:.3f}  macro AUC {m['roc_auc']['macro']:.3f}")
    if "mel_operating_point" in m:
        o = m["mel_operating_point"]
        print(f"  mel threshold {o['threshold']:.3f} (chosen on val): mel recall {o['mel_recall']:.3f}  "
              f"mel precision {o['mel_precision']:.3f}  balanced acc {o['balanced_accuracy']:.3f}")
    for c in CLASSES:
        p = m["per_class"][c]
        print(f"  {c:6s} precision {p['precision']:.2f}  recall {p['recall']:.2f}  f1 {p['f1-score']:.2f}  n={int(p['support'])}")


if __name__ == "__main__":
    main()
