# Project Plan: Skin Lesion Classification on HAM10000

## 1. Goal

Build an end-to-end image classifier for 7 types of skin lesion, and learn the core ML
workflow along the way: data exploration → leak-free splitting → preprocessing → transfer
learning → handling class imbalance → evaluating it honestly → explaining it → deploying it.

**Final deliverables**
1. A fine-tuned EfficientNet-B0 with a reproducible training pipeline.
2. A baseline-vs-weighted comparison that shows melanoma recall rising from X% to Y%.
3. An evaluation report: balanced accuracy, per-class recall, a confusion matrix.
4. Grad-CAM heatmaps that show where the model looks.
5. A Gradio web demo: upload a photo → class probabilities + heatmap.
6. A README that tells the story, plus a resume line.

**Success criteria (targets, not promises)**
| Metric (test set) | Target |
|---|---|
| Balanced accuracy | ≥ 0.75 (good), ≥ 0.80 (great) |
| Melanoma recall | Clearly higher than the unweighted baseline; aim for ≥ 0.70 |
| Leakage test | Passes: zero `lesion_id` overlap across splits |

## 2. The dataset at a glance

- **HAM10000** (Kaggle: `kmader/skin-cancer-mnist-ham10000`), about 3 GB.
- `HAM10000_metadata.csv`: `lesion_id, image_id, dx, dx_type, age, sex, localization`.
- Images: `HAM10000_images_part_1/` + `HAM10000_images_part_2/`, 600×450 JPG.
- 7 classes (approximate counts):

| code | name | count | danger |
|---|---|---|---|
| nv | melanocytic nevus (mole) | ~6,705 (67%) | benign |
| mel | melanoma | ~1,113 | **malignant** |
| bkl | benign keratosis | ~1,099 | benign |
| bcc | basal cell carcinoma | ~514 | **malignant** |
| akiec | actinic keratosis / Bowen's | ~327 | pre-malignant |
| vasc | vascular lesion | ~142 | benign |
| df | dermatofibroma | ~115 | benign |

- About 7,470 unique lesions, so many lesions have 2+ photos. **This is the leakage trap.**

## 3. High-level flow

```
 ┌──────────────┐   ┌──────────────┐   ┌─────────────────┐   ┌───────────────┐
 │ 1. Download  │──▶│ 2. Explore   │──▶│ 3. Split by     │──▶│ 4. Preprocess │
 │   (Kaggle)   │   │   (EDA)      │   │   lesion_id     │   │  + augment    │
 └──────────────┘   └──────────────┘   │ train/val/test  │   └───────┬───────┘
                                       └─────────────────┘           │
       ┌─────────────────────────────────────────────────────────────┘
       ▼
 ┌──────────────┐   ┌──────────────┐   ┌─────────────────┐   ┌───────────────┐
 │ 5a. Baseline │──▶│ 5b. Weighted │──▶│ 6. Evaluate     │──▶│ 7. Grad-CAM   │
 │  (no weights)│   │  loss (main) │   │  bal-acc, recall│   │  explanations │
 └──────────────┘   └──────────────┘   │  confusion mat. │   └───────┬───────┘
                                       └─────────────────┘           │
       ┌─────────────────────────────────────────────────────────────┘
       ▼
 ┌──────────────┐   ┌──────────────────────────────────┐   ┌───────────────┐
 │ 8. Gradio    │──▶│ 9. Go further: metadata fusion,  │──▶│ 10. README +  │
 │    demo      │   │    ISIC 2018 comparison, TTA     │   │  resume line  │
 └──────────────┘   └──────────────────────────────────┘   └───────────────┘
```

## 4. System architecture

```
                 configs/*.yaml
                       │
                       ▼
data/raw ──▶ scripts/make_splits.py ──▶ data/splits/{train,val,test}.csv
   │                                          │
   └──▶ scripts/preprocess.py (optional) ─────┤  (cached 256px images)
                                              ▼
                     src/data.py  (HAM10000Dataset, transforms, DataLoaders)
                                              │
                     src/model.py (timm EfficientNet-B0, 7-way head)
                                              │
                     src/train.py (loop, weighted CE, AdamW, cosine LR,
                                   early stop on val balanced-acc)
                                              │
                                              ▼
                     runs/<name>/  best.pt, config.yaml, history.csv
                                              │
              ┌───────────────────────────────┼─────────────────────────┐
              ▼                               ▼                         ▼
   src/evaluate.py                  src/gradcam.py               app/app.py (Gradio)
   metrics.json, confusion.png      heatmap overlays             upload → probs + CAM
```

## 5. Key design decisions (details in `DECISIONS.md`)

| Topic | Choice | Why |
|---|---|---|
| Model | `timm` EfficientNet-B0, ImageNet-pretrained | Small (5M params), strong, fast to fine-tune |
| Split | Stratified group split on `lesion_id`, 70/15/15 | No leakage, and class ratios are kept |
| Imbalance | Class-weighted cross-entropy (inverse frequency, normalised) | Simple, and easy to explain and measure |
| Selection metric | Validation **balanced accuracy** | Matches the ISIC 2018 metric and isn't fooled by `nv` |
| Compute | Local CPU for dev; **Kaggle Notebooks GPU** for all training (see `KAGGLE.md`) | No local NVIDIA GPU; Kaggle hosts the dataset and gives about 30 GPU-h/week free |
| Code → GPU | GitHub repo → `git clone` in the Kaggle notebook; results pulled back with `kaggle kernels output` | One codebase, nothing copied by hand |
| Tracking | YAML config + CSV history + JSON metrics per run | Simple and transparent. No MLOps tooling needed yet |
| Explainability | `pytorch-grad-cam` | Well-tested, and works with timm models |
| Demo | Gradio | A few lines of code, can be shared |

## 6. Phases & milestones

| # | Phase | Output | Milestone |
|---|---|---|---|
| 0 | Environment setup | venv, requirements, folders, .gitignore | `python -c "import torch, timm"` works |
| 1 | Download + EDA | `notebooks/01_eda.ipynb` | Can name the imbalance and the duplicates problem |
| 2 | Lesion-level split | `data/splits/*.csv`, `tests/test_split.py` | Leakage test passes |
| 3 | Dataset + transforms | `src/data.py` | Visualised augmented batch looks right |
| 4 | Model + training loop | `src/model.py`, `src/train.py` | `--fast-dev-run` works on CPU |
| 5 | Kaggle setup + Experiments A & B (on Kaggle GPU) | `notebooks/kaggle_train.ipynb`, `runs/exp_a_baseline`, `runs/exp_b_weighted` | **M1: first real trained model** |
| 6 | Evaluation | `src/evaluate.py`, metrics + plots | **M2: X% → Y% melanoma recall measured** |
| 7 | Grad-CAM | `src/gradcam.py`, `notebooks/03_gradcam.ipynb` | Heatmaps for correct & wrong cases |
| 8 | Gradio demo | `app/app.py` | **M3: working demo** |
| 9 | Go further (optional) | metadata fusion, TTA, ISIC comparison | Extra experiment beats Exp B on val |
| 10 | Write-up | README, final numbers, resume line | **M4: portfolio-ready** |

## 7. Experiments plan

All experiments use the same split, seed, image size and epoch budget. The only change is the
thing being tested.

| ID | Change | Purpose |
|---|---|---|
| A | No class weights | Baseline, showing what imbalance does |
| B | + class-weighted CE | Main model (the resume result) |
| C (opt.) | B + stronger augmentation | Does augmentation help the rare classes? |
| D (opt.) | B + metadata fusion (age, sex, localization) | "Go further" |
| E (opt.) | B + test-time augmentation (TTA) | Cheap gain at inference time |

## 8. Risks & mitigations

| Risk | Mitigation |
|---|---|
| Data leakage gives inflated scores | Group split + automated leakage test |
| CPU training too slow | Kaggle GPU; `--fast-dev-run` + subset mode locally; cache resized images |
| Overfitting rare classes (df, vasc ~100 images) | Augmentation, early stopping on val bal-acc, small model |
| Tiny validation counts → noisy metrics | Report per-class counts with recalls; optionally 5-fold CV later |
| Kaggle limits (~30 GPU-h/week, 12 h sessions) | Checkpoint every epoch; `--resume`; background "Save & Run All" runs; about 15–25 epochs per run |
| Local and Kaggle use different splits | Split CSVs committed to git; Kaggle never re-splits |
| Duplicate image folders in the Kaggle dataset | Deduplicate by `image_id`; assert 10,015 unique images |
| Grad-CAM misread as "proof" | Note in README that heatmaps are a sanity check, not a diagnosis |

## 9. Rough timeline (part-time learning pace)

| Week | Phases |
|---|---|
| 1 | 0, 1, 2 |
| 2 | 3, 4 |
| 3 | 5, 6 |
| 4 | 7, 8 |
| 5+ | 9, 10 |


---
**Outcome (2026-12-15):** see `README.md` and `docs/DECISIONS.md` D19/D22. Balanced accuracy 0.709 (target 0.75, missed); class weighting
did not beat the baseline on test; a val-tuned threshold raised melanoma recall 71% -> 79%.
