"""Train one experiment.

Usage: python -m src.train --config configs/local/weighted.yaml [--fast-dev-run] [--resume]
Writes <output_dir>/<run_name>/: config.yaml, history.csv, best.pt, last.pt.
The test split is never used here.
"""
import argparse
import math
import time
from itertools import islice
from pathlib import Path

import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score
from torch import nn

from src.config import CLASS_TO_IDX, CLASSES, ROOT, SPLITS_DIR, load_config
from src.data import make_loaders
from src.model import build_model
from src.utils import get_device, seed_everything


def compute_class_weights(labels, num_classes=len(CLASSES)):
    """Inverse class frequency, scaled so the weights add up to num_classes."""
    counts = torch.bincount(torch.tensor(labels), minlength=num_classes).float()
    if (counts == 0).any():
        raise ValueError(f"A class has no training images: {counts.tolist()}")
    weights = 1.0 / counts
    return weights / weights.sum() * num_classes


def make_scheduler(optimizer, warmup_steps, total_steps):
    """Learning rate: linear warm-up, then a cosine curve down towards zero."""

    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def train_one_epoch(model, loader, loss_fn, optimizer, scheduler, scaler, device, max_batches=None):
    """One pass over the training data. Returns the mean loss per image."""
    model.train()  # dropout on, batch-norm learns from each batch
    total, seen = 0.0, 0
    for images, labels in islice(loader, max_batches):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        with torch.autocast(device.type, enabled=scaler.is_enabled()):
            loss = loss_fn(model(images), labels)
        scaler.scale(loss).backward()  # gradients: how each weight affected the loss
        scaler.step(optimizer)         # nudge the weights
        scaler.update()
        scheduler.step()
        total += loss.item() * len(labels)
        seen += len(labels)
    return total / seen


@torch.no_grad()
def evaluate_epoch(model, loader, loss_fn, device, max_batches=None):
    """Score a split without changing the model."""
    model.eval()  # dropout off, batch-norm uses its stored statistics
    total, y_true, probs = 0.0, [], []
    for images, labels in islice(loader, max_batches):
        logits = model(images.to(device)).float()
        total += loss_fn(logits, labels.to(device)).item() * len(labels)
        y_true += labels.tolist()
        probs.append(logits.softmax(dim=1).cpu())
    probs = torch.cat(probs)
    y_pred = probs.argmax(dim=1).tolist()
    mel = CLASS_TO_IDX["mel"]
    return {
        "loss": total / len(y_true),
        "acc": accuracy_score(y_true, y_pred),
        "bal_acc": balanced_accuracy_score(y_true, y_pred),
        "mel_recall": recall_score([y == mel for y in y_true], [y == mel for y in y_pred], zero_division=0),
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": probs,
    }


def save(obj, path):
    """Write via a temporary file, so a killed session cannot leave a broken checkpoint."""
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def fit(cfg, resume=False, fast_dev_run=False, splits_dir=SPLITS_DIR):
    """Run a whole experiment and return its run folder."""
    max_batches = None
    if fast_dev_run:  # tiny smoke test: proves the code runs, the numbers mean nothing
        cfg = {**cfg, "epochs": 1, "run_name": cfg["run_name"] + "-devrun"}
        max_batches = 2

    run_dir = ROOT / cfg.get("output_dir", "runs") / cfg["run_name"]
    last = run_dir / "last.pt"
    if last.exists() and not resume and not fast_dev_run:
        raise SystemExit(f"{run_dir} already has a run. Use --resume, or delete or rename the folder.")
    if resume and not last.exists():
        raise SystemExit(f"Nothing to resume: {last} not found.")

    seed_everything(cfg["seed"])
    device = get_device()
    loaders = make_loaders(cfg, splits_dir=splits_dir)
    model = build_model(cfg["model"], pretrained=cfg["pretrained"], drop_rate=cfg["drop_rate"]).to(device)

    weights = None
    if cfg["class_weights"]:
        # From the whole training split, never from val or test.
        weights = compute_class_weights(pd.read_csv(Path(splits_dir) / "train.csv")["label"].values).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=cfg["label_smoothing"])

    steps = min(len(loaders["train"]), max_batches or len(loaders["train"]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = make_scheduler(optimizer, cfg["warmup_epochs"] * steps, cfg["epochs"] * steps)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")  # mixed precision on GPU only

    start, best, bad_epochs, history = 0, -1.0, 0, []
    if resume:
        state = torch.load(last, map_location=device, weights_only=True)
        for key, part in (("model", model), ("optimizer", optimizer), ("scheduler", scheduler), ("scaler", scaler)):
            part.load_state_dict(state[key])
        start, best = state["epoch"] + 1, state["best"]
        bad_epochs, history = state["bad_epochs"], state["history"]

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"{cfg['run_name']}: {cfg['model']} ({params:.1f}M params) on {device}, class weights: {cfg['class_weights']}")

    for epoch in range(start, cfg["epochs"]):
        if bad_epochs >= cfg["patience"]:
            print(f"Early stop: no improvement for {cfg['patience']} epochs.")
            break
        began = time.time()
        train_loss = train_one_epoch(model, loaders["train"], loss_fn, optimizer, scheduler, scaler, device, max_batches)
        val = evaluate_epoch(model, loaders["val"], loss_fn, device, max_batches)

        improved = val["bal_acc"] > best
        best = max(best, val["bal_acc"])
        bad_epochs = 0 if improved else bad_epochs + 1
        history.append({
            "epoch": epoch + 1, "train_loss": train_loss, "val_loss": val["loss"],
            "val_acc": float(val["acc"]), "val_bal_acc": float(val["bal_acc"]),
            "val_mel_recall": float(val["mel_recall"]), "seconds": round(time.time() - began),
        })
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

        if improved:
            save({"model": model.state_dict(), "config": cfg, "classes": CLASSES, "epoch": epoch}, run_dir / "best.pt")
        save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "epoch": epoch, "best": float(best), "bad_epochs": bad_epochs, "history": history,
        }, last)
        print(
            f"epoch {epoch + 1}/{cfg['epochs']}  train loss {train_loss:.3f}  val loss {val['loss']:.3f}  "
            f"acc {val['acc']:.3f}  bal-acc {val['bal_acc']:.3f}  mel recall {val['mel_recall']:.3f}  "
            f"{'* best' if improved else ''}  ({history[-1]['seconds']}s)"
        )
    return run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--fast-dev-run", action="store_true", help="2 batches per split, 1 epoch")
    parser.add_argument("--resume", action="store_true", help="continue from last.pt")
    args = parser.parse_args()
    run_dir = fit(load_config(args.config), resume=args.resume, fast_dev_run=args.fast_dev_run)
    print(f"Saved to {run_dir}")


if __name__ == "__main__":
    main()
