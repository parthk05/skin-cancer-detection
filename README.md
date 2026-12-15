# Skin lesion classification on HAM10000

A learning-first machine-learning project: classify dermoscopic skin-lesion images into 7 classes with a fine-tuned
EfficientNet-B0, evaluate it honestly, explain it with Grad-CAM and serve it in a small Gradio demo.

> ⚠️ **Educational project, not a medical device.** The model makes mistakes (especially melanoma vs benign moles) and was
> trained on one dataset. It cannot tell you whether a lesion is safe. See a dermatologist.

## Headline results

Held-out **test** split (1,502 images, 1,121 lesions the model never saw), scored once. Single run per model (seed 42).

| Model | Accuracy | **Balanced acc.** | Macro-F1 | **Mel recall** | Mel precision |
|---|---|---|---|---|---|
| Dummy: always predict `nv` | 0.668 | 0.143 | 0.114 | 0.00 | – |
| **A: baseline** (plain cross-entropy) | 0.802 | **0.709** | **0.707** | 0.713 | 0.49 |
| B: class-weighted loss | 0.740 | 0.685 | 0.634 | 0.689 | 0.40 |
| A + melanoma threshold (0.212, tuned on val) | 0.777 | 0.686 | 0.686 | **0.790** | 0.42 |

Why accuracy is not the headline: 67% of images are common moles (`nv`), so "always nv" scores 67% accuracy while finding no
melanoma at all. Balanced accuracy is the mean of per-class recall.

**What worked and what didn't (read this part):**

- Fine-tuning learns real signal: balanced accuracy 0.71 vs 0.14 for the dummy, macro one-vs-rest AUC 0.965.
- **Class weighting did not help reliably.** On validation it looked better (balanced accuracy 0.709 vs 0.652), but on test the
  baseline won (0.709 vs 0.685). With 20–170 test images per rare class and one seed per model, differences of a few points are
  mostly noise. The honest conclusion is "no reliable gain from weighting here".
- **A decision threshold did help melanoma.** Choosing a melanoma probability cutoff on *validation* (to reach 80% recall) and
  applying it unchanged to test raised melanoma recall from 71% to 79%, at the price of precision (49% → 42%): more false alarms.
- The plan's target of balanced accuracy ≥ 0.75 was **not** reached (0.709).

### Per-class recall on test

| | akiec | bcc | bkl | df | mel | nv | vasc |
|---|---|---|---|---|---|---|---|
| A baseline | 0.63 | 0.70 | 0.58 | 0.60 | 0.71 | 0.87 | 0.86 |
| B weighted | 0.69 | 0.83 | 0.59 | 0.60 | 0.69 | 0.77 | 0.62 |

Test images per class: akiec 52, bcc 71, bkl 167, df 20, mel 167, nv 1004, vasc 21.

![Confusion matrix, model A, test](docs/figures/confusion_test_A.png)

The biggest confusions are melanoma ↔ nevus and melanoma ↔ benign keratosis (`bkl`). Both are visually similar lesions.

### Grad-CAM: where does the model look?

![Grad-CAM grid](docs/figures/gradcam_grid.png)

Each pair is *what the model saw* and *Grad-CAM for the predicted class* (random validation examples, 2 correct + 2 wrong per class,
fixed seed). The heat sits on the lesion in nearly every example, including the wrong ones, so the errors look like genuine ambiguity
rather than the model looking at the wrong thing. On 300 validation images the share of heat near the image borders was low
(0.12–0.34 vs 0.64 if spread evenly), and hair or dermoscope bubbles drew little heat. Caveat: Grad-CAM is coarse and HAM10000 lesions
are mostly centred, so this does not rule out subtler shortcuts. Details: `notebooks/03_gradcam.ipynb`.

## The part that matters most: a leak-free split

HAM10000 has 10,015 images but only **7,470 lesions**: many lesions were photographed several times. A random image-level split
puts near-duplicate photos of the same lesion in both train and test and inflates the score (in our data, **36.1% of test images
would have a sibling photo in train**). We split **by `lesion_id`**, stratified by class, 70/15/15:

| | Images | Lesions | Mel images |
|---|---|---|---|
| train | 6,981 | 5,229 | 773 |
| val | 1,532 | 1,120 | 173 |
| test | 1,502 | 1,121 | 167 |

`tests/test_split.py` checks that no lesion or image appears in two splits. The split CSVs are committed so every environment
uses the identical split. Rules followed throughout: models, early stopping and thresholds are chosen on validation only; class
weights come from the training split only; the test split was scored once.

## Approach

- **Model:** `timm` EfficientNet-B0, ImageNet-pretrained, new 7-way head (small-weight init), dropout 0.2. About 4M parameters.
- **Data:** 224 px crops; train-time flips, rotation, mild crop and brightness/contrast jitter. No hue or saturation jitter, because
  colour is diagnostic. ImageNet normalisation.
- **Training:** AdamW (lr 3e-4), cosine schedule with 1 warm-up epoch, early stopping on validation balanced accuracy (patience 5),
  mixed precision on GPU. Both runs stopped after 13 epochs and `best.pt` came from epoch 8. About 41 s per epoch on a Kaggle T4.
- **Experiments:** A (plain loss) vs B (inverse-frequency class weights), identical in everything else.
- **Evaluation:** balanced accuracy, macro-F1, per-class precision/recall/F1, one-vs-rest ROC-AUC, row-normalised confusion matrices.
- **Explainability:** Grad-CAM on the last feature map (`bn2`).
- **Demo:** Gradio app showing the top-3 classes and the heatmap, using run A.

## Run it

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

python -m scripts.download_data            # needs a Kaggle token in ~/.kaggle/
pytest -q                                  # 35 tests, incl. the split-leakage test
python -m src.train --config configs/local/weighted.yaml --fast-dev-run     # CPU smoke test
python -m src.evaluate --run runs/exp_a_baseline --split val                # scores a trained run
python app/app.py                          # demo at http://127.0.0.1:7860
```

Full training ran on Kaggle GPUs (`python -m scripts.kaggle_run`, see `docs/KAGGLE.md`). Trained weights and `runs/` are not in git:
to use the demo, put a run's `best.pt` at `runs/exp_a_baseline/best.pt` or pass `--run <folder>`.
The demo needs no GPU (about 0.5 s per image on CPU).

## Repository guide

| Path | What |
|---|---|
| `src/` | importable code: `data`, `split`, `model`, `train`, `evaluate`, `gradcam`, `config`, `utils` |
| `configs/` | `base.yaml` plus `local/` and `kaggle/` environment and experiment configs |
| `notebooks/` | `01_eda` (data), `02_results` (curves, per-class metrics, test results), `03_gradcam`, `kaggle_train` |
| `app/` | Gradio demo and a few example images |
| `data/splits/` | the frozen train/val/test CSVs |
| `docs/` | `PLAN`, `IMPLEMENTATION`, `PROGRESS`, `DECISIONS` (D1–D22, what was chosen and why), `LEARNING`, `KAGGLE` |

## Limitations

- **One dataset.** HAM10000 comes from two clinics and is mostly lighter skin tones; the model is not validated on other skin types,
  cameras or populations.
- **Dermoscopic images only.** Phone photos look different and the model is not expected to work on them.
- **Internal test split.** The test set comes from the same collection as training, so real-world performance would likely be lower.
  Scores are not comparable with leaderboards that use an official test set (not attempted here).
- **Small classes, one seed.** `df` and `vasc` have about 20 test images each and every model was trained once, so per-class numbers and
  the A-vs-B gap carry wide uncertainty (about ±7 points on melanoma recall).
- **Melanoma precision is low.** At 71% recall precision is 49%, and 42% at the 79%-recall operating point.
- **Not a clinical tool.** No clinical validation, no calibration study, no consideration of patient history.

## Credits

Data: Tschandl, Rosendahl & Kittler, *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented
skin lesions*, Scientific Data 5, 180161 (2018). Check the dataset page for its licence (non-commercial use).
