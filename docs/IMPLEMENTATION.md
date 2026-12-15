# Implementation Guide (Low-Level)

Step-by-step tasks for each phase. Each step lists the **files** it touches, **what to build**,
and a **done when** check. Tick the matching box in `PROGRESS.md` as you go.

Class order everywhere: `CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]`.

---

## Phase 0: Environment setup

**Learn:** virtual environments, why dependency versions are pinned, CPU vs GPU in PyTorch.

| Step | Task | Files |
|---|---|---|
| 0.1 | Create the venv: `python -m venv .venv`, then activate it | – |
| 0.2 | Install the CPU build of PyTorch locally (`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`) | – |
| 0.3 | Write `requirements.txt` with exact local versions (`pytest.ini` puts the repo root on the import path): `torch, torchvision, timm, pandas, numpy, scikit-learn, matplotlib, seaborn, pillow, pyyaml, tqdm, grad-cam, gradio, kaggle, pytest, jupyter` | `requirements.txt`, `pytest.ini` |
| 0.4 | Create the folder layout from `CLAUDE.md`, with `__init__.py` in `src/` and `scripts/` | dirs |
| 0.5 | Write `.gitignore`: `.venv/ data/raw/ data/processed/ runs/ *.pt __pycache__/ .ipynb_checkpoints/ kaggle.json`. Leave `data/splits/` tracked. | `.gitignore` |
| 0.6 | `src/utils.py`: `seed_everything(seed)` (python, numpy, torch), `get_device()` (cuda → mps → cpu) | `src/utils.py` |
| 0.7 | `src/config.py`: `CLASSES`, `CLASS_TO_IDX`, `load_config(path) -> dict` (YAML, with `extends:` support), default paths. Test in `tests/test_setup.py` | `src/config.py`, `tests/test_setup.py` |

**Done when:** `python -c "import torch, timm, gradio; print(torch.__version__)"` works, and
`get_device()` prints `cpu`.

---

## Phase 1: Download & explore the data

**Learn:** what dermoscopy images look like, class imbalance, why metadata matters.

| Step | Task | Files |
|---|---|---|
| 1.1 | Kaggle account + phone verification + API token at `%USERPROFILE%\.kaggle\access_token` or `kaggle.json` (`KAGGLE.md` K.1–K.2). **Never commit it.** | – |
| 1.2 | `scripts/download_data.py`: download `kmader/skin-cancer-mnist-ham10000` into `data/raw/` and unzip it (a few GB, needed locally for EDA, splits, Grad-CAM and demo examples). Skip the download if the files already exist. | `scripts/download_data.py` |
| 1.3 | `build_image_index(image_root)`: search recursively for `*.jpg` → `{image_id: path}`. **Keep only the first copy of each `image_id`**, because the Kaggle copy also has lowercase duplicate folders. Assert exactly 10,015 unique ids. Works for both `data/raw` and `/kaggle/input/...`. | `src/data.py` (`build_image_index`) |
| 1.4 | EDA notebook, part A, **tables**: rows and nulls per column; images per class (count and %); unique `lesion_id`s; images-per-lesion distribution; `dx_type` breakdown | `notebooks/01_eda.ipynb` |
| 1.5 | EDA part B, **plots**: class bar chart; age histogram by class; sex by class; localization by class (heatmap) | same |
| 1.6 | EDA part C, **images**: a 7×5 grid (5 random images per class, fixed seed). Also show one lesion that has 3+ photos, so the near-duplicates are visible. | same |
| 1.7 | Write 5–10 bullet findings at the bottom of the notebook (e.g. "nv = 67% → accuracy is misleading", "age has 57 NaNs", "`localization` has an 'unknown' value") | same |

**Done when:** you can explain, without looking, why "always predict nv" scores about 67%
accuracy and why a random split leaks.

**Pitfalls:** `age` has missing values and `sex`/`localization` contain `"unknown"`. Note these
now, because they matter in Phase 9.

---

## Phase 2: Split the data the right way

**Learn:** data leakage, grouped splits, stratification, why there are 3 splits and not 2.

| Step | Task | Files |
|---|---|---|
| 2.1 | Build a **lesion-level table**: one row per `lesion_id` with its `dx`. Check that every lesion has exactly one `dx`. | `src/split.py` |
| 2.2 | Split the *lesions* with `StratifiedGroupKFold` (sklearn), or with `train_test_split(stratify=dx)` on the lesion table: 70 / 15 / 15, `seed=42` | `src/split.py` (`make_splits(meta, seed, ratios)`) |
| 2.3 | Map the lesions back to images and write `data/splits/train.csv`, `val.csv` and `test.csv` (all metadata columns plus `label`, with **no absolute paths**: paths are resolved at load time from `image_id` + the config's `image_root`). **Commit these CSVs** so Kaggle uses the identical split. Refuses to overwrite existing files without `--force`. | `scripts/make_splits.py` |
| 2.4 | Print a summary table: images and lesions per split per class. Check that every class appears in every split. | same |
| 2.5 | `tests/test_split.py`: (a) no `lesion_id` is in two splits, (b) no `image_id` is in two splits, (c) the splits together are exactly all 10,015 images, (d) class proportions are within about 2% of the overall proportions | `tests/test_split.py` |
| 2.6 | **Learning experiment (optional, 10 min):** write down how many test images have a "sibling" photo in train under a *random image split*. This number is the size of the leak. | notebook cell |

**Done when:** `pytest tests/test_split.py` passes and the split CSVs are saved. Never
regenerate them after Phase 5 starts.

---

## Phase 3: Prepare the images (Dataset + transforms)

**Learn:** tensors, normalisation, data augmentation, DataLoader batching.

| Step | Task | Files |
|---|---|---|
| 3.1 | *(Optional but recommended for CPU)* `scripts/preprocess.py`: resize every image so its short side is 256 px and save it to `data/processed/`. Loading then runs several times faster. | `scripts/preprocess.py` |
| 3.2 | `HAM10000Dataset(df, transform)`: `__getitem__` opens `path` with PIL → `RGB` → transform → returns `(tensor, label)`. Optionally also returns metadata (Phase 9). | `src/data.py` |
| 3.3 | `get_transforms(split, img_size=224)`. **Train:** `RandomResizedCrop(224, scale=(0.8,1.0))`, `RandomHorizontalFlip`, `RandomVerticalFlip`, `RandomRotation(20)`, `ColorJitter(brightness=0.2, contrast=0.2)`, `ToTensor`, `Normalize(ImageNet mean/std)`. **Val/test:** `Resize(256)` → `CenterCrop(224)` → `ToTensor` → `Normalize` | `src/data.py` |
| 3.4 | `make_loaders(cfg)` builds the train/val/test DataLoaders (`shuffle` only for train, `num_workers` from the config, `pin_memory` when on CUDA). Config keys: `image_root` (relative to the repo root, or absolute), `img_size`, `batch_size`, `num_workers`, `subset`, `seed` | `src/data.py` |
| 3.5 | `subset` option in the config (e.g. 200 images per split) for fast CPU debugging | `src/data.py` |
| 3.6 | Sanity notebook cell: show 16 augmented training images (de-normalised) with their labels | `notebooks/01_eda.ipynb` or a new cell |
| 3.7 | `tests/test_dataset.py`: one item has shape `(3,224,224)`, its label is in `[0,6]`, and a batch has shape `(B,3,224,224)` | `tests/test_dataset.py` |

**Done when:** the augmented images look like realistic lesions (not destroyed) and the tests
pass.

**Pitfalls:** don't use strong hue/saturation jitter, because colour is diagnostic. Normalise
with ImageNet stats because the backbone was pretrained on them.

---

## Phase 4: Model + training loop

**Learn:** transfer learning, logits / softmax, cross-entropy, optimisers, LR schedules,
train vs eval mode, checkpoints.

| Step | Task | Files |
|---|---|---|
| 4.1 | `build_model(name, num_classes=7, pretrained=True, drop_rate=0.2)` → `timm.create_model(...)`. Re-initialise the new head with small weights (D13). `train.py` prints the parameter count. | `src/model.py` |
| 4.2 | `compute_class_weights(train_df)`: `w = 1/count`, then `w = w / w.sum() * n_classes` (the starter code). **Training split only.** | `src/train.py` or `src/utils.py` |
| 4.3 | Loss: `nn.CrossEntropyLoss(weight=w if cfg.class_weights else None, label_smoothing=cfg.label_smoothing)` | `src/train.py` |
| 4.4 | Optimiser `AdamW(lr=3e-4, weight_decay=1e-4)`; scheduler: cosine with 1 warm-up epoch | `src/train.py` |
| 4.5 | `train_one_epoch(model, loader, loss_fn, opt, scaler, device)`: `model.train()`, forward, backward, step. Use AMP (`torch.autocast`) only on CUDA. Returns the mean loss. | `src/train.py` |
| 4.6 | `evaluate_epoch(model, loader, device)`: `model.eval()` + `torch.no_grad()`; collects `y_true`, `y_pred` and `probs`. Returns loss, accuracy, **balanced accuracy** and mel recall. | `src/train.py` (reused by `evaluate.py`) |
| 4.7 | Main loop: for each epoch, train → validate → append a row to `history.csv` → if val balanced-acc improved, save `best.pt` → early-stop after `patience` epochs without improvement. Always save `last.pt` (for resuming). | `src/train.py` |
| 4.8 | CLI: `--config`, `--fast-dev-run` (2 batches per split, 1 epoch), `--resume`. Copy the config into `runs/<name>/config.yaml`. | `src/train.py` |
| 4.9 | `configs/base.yaml`: `model, img_size, batch_size=32, epochs=20, lr, weight_decay, patience=5, class_weights, label_smoothing=0.0, seed=42, run_name`. Each `env.yaml` sets only `image_root`, `output_dir`, `num_workers` and (Kaggle) `batch_size`, and extends `base.yaml`. `baseline.yaml` / `weighted.yaml` extend `env.yaml`. No metadata path is needed: the split CSVs carry the metadata. Local: `data/processed`, `runs/`, 0 workers. Kaggle: `/kaggle/input/datasets/kmader/skin-cancer-mnist-ham10000`, `/kaggle/working/runs`, 2–4 workers, batch 64. | `configs/base.yaml`, `configs/local/`, `configs/kaggle/` |
| 4.10 | `--resume` loads `last.pt` (model, optimizer, scheduler, scaler, epoch, best metric) so that a run cut off by Kaggle's 12 h limit can continue | `src/train.py` |

**Done when:** `python -m src.train --config configs/weighted.yaml --fast-dev-run` finishes on
CPU in under a few minutes and writes a run folder.

**Pitfalls:** forgetting `model.eval()` (dropout and batch-norm then behave differently);
computing metrics on augmented val data; saving the model only at the last epoch.

---

## Phase 5: Run the experiments (A: baseline, B: weighted)

**Learn:** controlled experiments, reading learning curves, overfitting.

| Step | Task | Files |
|---|---|---|
| 5.1 | `configs/{local,kaggle}/baseline.yaml` (`class_weights: false`) and `.../weighted.yaml` (`class_weights: true`). Nothing else differs. | `configs/` |
| 5.2 | Push the repo to GitHub (`KAGGLE.md` K.3). Create the Kaggle notebook (K.4): GPU T4, Internet on, dataset attached. | GitHub, Kaggle |
| 5.3 | `notebooks/kaggle_train.ipynb` from the template in `KAGGLE.md` §4: clone → `pip install grad-cam` → check the GPU → run the split leakage test → train | `notebooks/kaggle_train.ipynb` |
| 5.4 | **Smoke test on Kaggle**: an interactive session with `--fast-dev-run`. Confirm that `cuda` is used, the paths resolve, 10,015 images are indexed, and the run folder appears in `/kaggle/working/runs` | – |
| 5.5 | Exp A: "Save & Run All" with `configs/kaggle/baseline.yaml`, then `kaggle kernels output ... -p runs/` (best.pt, last.pt, history.csv, config). Log the notebook version + git commit. | – |
| 5.6 | Exp B: the same, with `configs/kaggle/weighted.yaml` | – |
| 5.7 | Plot the train/val loss and val balanced-acc curves for both runs (locally, from the downloaded `history.csv`). Where did each one peak? Is either overfitting? | `notebooks/02_results.ipynb` |
| 5.8 | Record both runs in `DECISIONS.md` / `PROGRESS.md` (epochs, best val bal-acc, val mel recall, Kaggle version, commit) | docs |

**Done when:** both runs have a `best.pt` and you can say, from the val numbers, which one is
better *and for which classes*.

---

## Phase 6: Measure what matters (evaluation)

**Learn:** confusion matrices, precision vs recall, balanced accuracy, macro-F1, ROC-AUC,
sensitivity/specificity trade-offs.

| Step | Task | Files |
|---|---|---|
| 6.1 | `src/evaluate.py --run <dir> --split {val,test}`: loads `best.pt`, runs inference and saves `preds_<split>.csv` (image_id, y_true, y_pred, 7 probs). Reads the original images via `configs/local/eval.yaml` (D17). | `src/evaluate.py` |
| 6.2 | Metrics → `metrics_<split>.json`: accuracy, balanced accuracy, macro-F1, per-class precision/recall/F1/support (`classification_report`), one-vs-rest ROC-AUC per class + macro | same |
| 6.3 | Plots: confusion matrix (counts **and** row-normalised), per-class recall bar chart comparing A vs B | same + `02_results.ipynb` |
| 6.4 | "Always-nv" dummy baseline (`sklearn.dummy.DummyClassifier`) metrics, kept for contrast in the README | `02_results.ipynb` |
| 6.5 | *(Optional)* Melanoma operating point: on **val**, find the probability threshold for `mel` that reaches recall ≥ 0.80, then report the precision cost on test | `02_results.ipynb` |
| 6.6 | **Run on the test set once**, for A and B. Fill in the X% → Y% melanoma recall. | – |
| 6.7 | Error analysis: view the 16 most confident wrong predictions. Which classes get confused (mel ↔ nv, bkl ↔ mel)? | `02_results.ipynb` |

**Done when:** you have a final results table (A vs B vs dummy) with bal-acc, mel recall and
macro-F1 on test, plus a confusion matrix image.

---

## Phase 7: Explain it (Grad-CAM)

**Learn:** how CNNs build spatial features, gradients with respect to activations, the limits of
saliency maps.

| Step | Task | Files |
|---|---|---|
| 7.1 | `src/gradcam.py`: `explain(model, pil_img, target_class=None) -> (overlay_np, probs)` using `pytorch_grad_cam.GradCAM`. Target layer for timm EfficientNet-B0: `model.conv_head` (check by printing the model; `model.blocks[-1]` also works). | `src/gradcam.py` |
| 7.2 | Use the **val/test transform** for the model input, and overlay the CAM on the resized original (`show_cam_on_image`) | same |
| 7.3 | Notebook grid: per class, 2 correct and 2 wrong predictions → original, heatmap, predicted/true labels | `notebooks/03_gradcam.ipynb` |
| 7.4 | Look for shortcut learning: does the model focus on rulers, ink marks, hair or dark vignette corners instead of the lesion? Write your observations down. | same |

**Done when:** you have a figure that's good enough for the README, and written notes on
where the model's attention is right or suspicious.

---

## Phase 8: Gradio demo

**Learn:** model inference packaging, preprocessing parity between training and serving.

| Step | Task | Files |
|---|---|---|
| 8.1 | `app/app.py`: load `best.pt` once at startup (CPU), reuse `get_transforms("val")` and `explain()` from `src/` | `app/app.py` |
| 8.2 | UI: `gr.Image(type="pil")` input → outputs: `gr.Label(num_top_classes=3)` (full class names), `gr.Image` (Grad-CAM overlay) | same |
| 8.3 | Add `examples=[...]`: 1 image per class from the **test** split (copied to `app/examples/`) | same |
| 8.4 | A clear disclaimer at the top: *"Educational demo, not a medical device. See a dermatologist."* | same |
| 8.5 | *(Optional)* Deploy to Hugging Face Spaces (needs `requirements.txt` + `app.py` + weights, via Git LFS or a model repo) | – |

**Done when:** `python app/app.py` opens locally, and uploading an example returns probabilities
and a heatmap in about 1–2 s on CPU.

---

## Phase 9: Go further (optional)

| Step | Task | Notes |
|---|---|---|
| 9.1 | **Metadata fusion**: encode `age` (impute the median, scale to 0–1, add a missing flag), `sex` (one-hot incl. unknown) and `localization` (one-hot). The model is `image_features (1280) ⊕ MLP(meta) → classifier`. | `src/model.py::FusionModel`; Dataset returns `(img, meta, label)`. Experiment D. |
| 9.2 | **TTA**: average the predictions over flips (and 90° rotations) at test time | Experiment E. A cheap gain. |
| 9.3 | **ISIC 2018 comparison**: Task 3 ranks entries by balanced multiclass accuracy. Look up the leaderboard and put your score next to it, with the caveat that the test sets differ (internal split vs the official ISIC test set). | README section |
| 9.0 | All Phase 9 training runs go on Kaggle, like Phase 5 (a new `configs/kaggle/*.yaml` for each experiment) | |
| 9.4 | Other ideas: a bigger backbone (EfficientNet-B3 / ConvNeXt-T), focal loss, a weighted sampler instead of a weighted loss, 5-fold CV for stable estimates | One change per experiment |

---

## Phase 10: Write-up

| Step | Task |
|---|---|
| 10.1 | README: problem, dataset, leakage-safe split, approach, the results table (dummy / A / B / extras), confusion matrix, Grad-CAM figure, demo GIF or link, how to run it, limitations, disclaimer |
| 10.2 | Limitations section: one dataset, mostly lighter skin tones, dermoscopic images (not phone photos), internal test split |
| 10.3 | Fill in the resume line with the real numbers: *"Fine-tuned an EfficientNet on 10,015 skin lesion images (HAM10000), using class weighting to raise melanoma recall from X% to Y%, with Grad-CAM explanations and a live demo."* |
| 10.4 | Final clean-up: `pytest` passes, the configs are committed, the commands in CLAUDE.md are verified |
