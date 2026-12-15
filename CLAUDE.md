# CLAUDE.md

Guidance for Claude Code (and humans) working in this repository.

## What this project is

A **learning-first** machine learning project: classify dermoscopic skin-lesion images from
**HAM10000** (10,015 images, 7 classes) with a fine-tuned pretrained CNN (EfficientNet-B0 via
`timm`). It also has Grad-CAM explanations and a Gradio upload-a-photo demo.

The owner is **learning ML through this project**. Building it and understanding it matter equally.

> ⚠️ Educational project only. This is not a medical device. Every user-facing surface
> (demo, README) must say so.

## Plan documents (read these first)

| File | Purpose |
|---|---|
| `docs/PLAN.md` | High-level plan: goals, architecture, data flow, phases, milestones |
| `docs/IMPLEMENTATION.md` | Low-level, step-by-step tasks per phase, with files, functions and "done when" checks |
| `docs/PROGRESS.md` | Checklist tracker. **Update it when a step is finished.** |
| `docs/DECISIONS.md` | Decision log (what was chosen and why). Add an entry for any non-trivial choice. |
| `docs/LEARNING.md` | The ML concepts each phase teaches, plus a running notes/Q&A section |
| `docs/KAGGLE.md` | Runbook for GPU training on Kaggle Notebooks: setup, paths, template, limits, syncing results |

## How to work with the owner (learning mode)

- **Work phase by phase**, in the order in `docs/IMPLEMENTATION.md`. Don't jump ahead and build
  later phases early.
- **Before writing code for a step**, explain in 2–5 sentences *what* we're about to do and *why*,
  in plain language.
- **After a step**, point out the one or two lines that matter most and what would break without
  them.
- Prefer **small, readable code** to clever abstractions. No frameworks on top of PyTorch
  (no Lightning or Hydra) unless the owner asks for one. Plain PyTorch training loops teach more.
- When there is a result (a metric, a plot), ask the owner what they *expected* before
  interpreting it, when that's useful.
- Add new concepts and answers to the owner's questions to `docs/LEARNING.md`.

## Keeping docs in sync

Every change to code, commands, layout or a decision updates the docs **in the same commit**:

- step finished → tick it in `docs/PROGRESS.md`
- new or changed command, path, convention → `CLAUDE.md` (and `docs/KAGGLE.md` if it affects Kaggle)
- choice that differs from or adds to the plan → `docs/DECISIONS.md`, then fix `docs/IMPLEMENTATION.md`
- new concept or question from the owner → `docs/LEARNING.md`

## Current status

Phases 0 (environment) and 1 (download + EDA, `notebooks/01_eda.ipynb`) are done. Phase 2 (lesion-level split) is done: `data/splits/*.csv` are frozen, don't regenerate them.
Phase 3 (Dataset + transforms, `src/data.py`) is done.
Phase 4 (model + training loop, `src/model.py`, `src/train.py`, `configs/`) is done.
Phase 5 (Experiments A and B on Kaggle, curves in `notebooks/02_results.ipynb`) is done.
Phase 6 (evaluation) is done: A and B are scored on test, once (`runs/*/metrics_test.json`). Do not re-run the test split.
Phase 7 (Grad-CAM, `src/gradcam.py`, `notebooks/03_gradcam.ipynb`) is done.
Phase 8 (Gradio demo, `app/app.py`) is done except the optional Hugging Face deploy (8.5).
Phase 10 (README, limitations, resume line, clean-up) is done. The core project is complete.
Optional: Phase 9 extras (e.g. several seeds per model, TTA, metadata fusion) and the Hugging Face deploy (8.5).

## Non-negotiable ML rules for this repo

1. **Split by `lesion_id`, never by `image_id`.** Some lesions have several photos. A
   leakage test (`tests/test_split.py`) must pass.
2. **The test set is touched once**, at the end, for final numbers. Choose models,
   hyperparameters, early stopping and thresholds on **validation** only.
3. **Accuracy is never the headline metric.** Report balanced accuracy (mean per-class recall),
   per-class recall (especially `mel`), macro-F1 and a confusion matrix.
4. **Class weights are computed from the training split only.**
5. **Reproducibility:** every run has a fixed seed, a saved config and a run folder under `runs/`.
6. **Baseline first:** the unweighted run (Exp A) must exist so that the weighted run (Exp B)
   has something to compare against. This gives the "melanoma recall X% → Y%" result.

## Environment

- OS: Windows 11, PowerShell. Python 3.12.
- **There is no local NVIDIA GPU. All GPU work runs on Kaggle Notebooks** (see `docs/KAGGLE.md`).
  Run EDA, splitting, debugging (`--fast-dev-run`), evaluation, Grad-CAM and the demo
  locally on CPU. Run full training on Kaggle, with the code pulled from GitHub and the dataset
  attached as `kmader/skin-cancer-mnist-ham10000`.
- The code must run unchanged on both: **only config paths differ**
  (`configs/local/env.yaml` vs `configs/kaggle/env.yaml`, both extending `configs/base.yaml`).
- Kaggle realities to keep in mind:
  - `/kaggle/input` is read-only. Write outputs to `/kaggle/working/runs/`.
  - The dataset has duplicate lowercase image folders, so deduplicate by `image_id`.
  - Sessions last at most 12 h. Save `last.pt` every epoch so `--resume` can pick up.
  - torch, timm and sklearn are preinstalled. Install only what's missing (e.g. `grad-cam`).
- Split CSVs (`data/splits/*.csv`) **are committed to git** so both environments use the same split.
- Windows + DataLoader: scripts that use `num_workers > 0` need an
  `if __name__ == "__main__":` guard.

## Repository layout (target)

```
configs/            base.yaml + {local,kaggle}/{env,baseline,weighted}.yaml (env.yaml = paths, workers)
data/               raw/ and processed/ gitignored; splits/*.csv COMMITTED
notebooks/          01_eda, 02_results, 03_gradcam (local), kaggle_train (runs on Kaggle GPU)
src/                importable code: config, data, split, model, train, evaluate, gradcam, utils
scripts/            CLI entry points: download_data, make_splits, preprocess, kaggle_run
app/                Gradio demo (app.py)
tests/              pytest: split leakage, dataset shapes, label mapping
runs/               (gitignored) one folder per experiment: config, checkpoints, metrics, plots
docs/               plan documents
```

Core logic belongs in `src/`. Notebooks import from `src/` and never define the training logic.

## Commands (fill in as each phase is built)

```powershell
# setup
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# data
python -m scripts.download_data          # token in ~/.kaggle/ (access_token or kaggle.json)
jupyter notebook notebooks/01_eda.ipynb  # data exploration
python -m scripts.make_splits            # already done; refuses to overwrite without --force
python -m scripts.preprocess             # cache 256px copies in data/processed/ (~4x faster loading)

# train / evaluate
python -m src.train --config configs/local/weighted.yaml --fast-dev-run   # local CPU smoke test
# full training runs on Kaggle (push to GitHub first; see docs/KAGGLE.md):
python -m scripts.kaggle_run --smoke                                      # setup check
python -m scripts.kaggle_run                                              # experiments A and B
kaggle kernels output <user>/skin-cancer-train -p kaggle_output           # pull results back
python -m src.evaluate --run runs/<run_name> --split val   # reads data/raw (configs/local/eval.yaml); test is scored once

# demo & tests
python -m scripts.make_examples                 # 1 test image per class -> app/examples/
python app/app.py                               # needs runs/exp_a_baseline/best.pt (not in git)
pytest -q
```

## Conventions

- Class order (label index) is fixed and alphabetical:
  `["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]`. It is defined once in `src/config.py`.
- Seeds: `42` by default, set via `src/utils.py::seed_everything`.
- Don't commit images, checkpoints or `runs/` to git. Split CSVs are the exception: they are committed.
- Commit after each completed step, with a message that names the phase and step
  (e.g. `phase2: lesion-level split + leakage test`).
