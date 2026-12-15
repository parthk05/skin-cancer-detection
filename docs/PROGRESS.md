# Progress Tracker

Tick a box when its step in `IMPLEMENTATION.md` is finished. Record results in the table at the
bottom.

## Phase 0: Environment
- [x] 0.1 venv  - [x] 0.2 torch (CPU)  - [x] 0.3 requirements.txt  - [x] 0.4 folders
- [x] 0.5 .gitignore  - [x] 0.6 utils.py  - [x] 0.7 config.py

Done 2026-12-15: torch 2.15.0+cpu, `get_device()` → cpu, 3 tests pass.

## Phase 1: Download & EDA
- [x] 1.1 Kaggle token  - [x] 1.2 download script  - [x] 1.3 image index
- [x] 1.4 tables  - [x] 1.5 plots  - [x] 1.6 image grid  - [x] 1.7 findings

Done 2026-12-15: 10,015 images / 7,470 lesions, 6 tests pass.

## Phase 2: Split
- [x] 2.1 lesion table  - [x] 2.2 grouped stratified split  - [x] 2.3 split CSVs
- [x] 2.4 summary  - [x] 2.5 leakage test passes  - [x] 2.6 (opt) leak-size experiment

Done 2026-12-15 (seed 42), 12 tests pass. Images 6981 / 1532 / 1502, lesions 5229 / 1120 / 1121,
mel images 773 / 173 / 167. A random image split would put 36.1% of test images next to a
sibling in train; ours: 0%.

## Phase 3: Dataset & transforms
- [x] 3.1 (opt) preprocess cache  - [x] 3.2 Dataset  - [x] 3.3 transforms  - [x] 3.4 loaders
- [x] 3.5 subset mode  - [x] 3.6 augmentation preview  - [x] 3.7 tests

Done 2026-12-15: 18 tests pass. Cache is 243 MB; val loading 311 images/s vs 71 from the
originals (CPU, 0 workers).

## Phase 4: Model & training loop
- [x] 4.1 model  - [x] 4.2 class weights  - [x] 4.3 loss  - [x] 4.4 optim/sched
- [x] 4.5 train epoch  - [x] 4.6 eval epoch  - [x] 4.7 main loop + checkpoints
- [x] 4.8 CLI + fast-dev-run  - [x] 4.9 configs (base/local/kaggle)  - [x] 4.10 resume

Done 2026-12-15: 25 tests pass; `--fast-dev-run` works on CPU for A and B.

## Phase 5: Experiments (on Kaggle GPU)
- [x] 5.1 configs A/B  - [x] 5.2 GitHub + Kaggle notebook  - [x] 5.3 kaggle_train.ipynb
- [x] 5.4 Kaggle smoke test  - [x] 5.5 Exp A  - [x] 5.6 Exp B
- [x] 5.7 learning curves  - [x] 5.8 recorded

Done 2026-12-15: A and B trained on Kaggle (see log below); curves in `notebooks/02_results.ipynb`; D16 logged.

## Kaggle runs log
| Run | Notebook version | Git commit | GPU | Epochs | Wall time | Notes |
|---|---|---|---|---|---|---|
| smoke (A+B, 2 batches) | skin-cancer-smoke v1 | a1dc4cb | 2x T4 (one used) | 1 | ~2 min GPU | torch 2.11.0, timm 1.0.30; checkpoint loads locally. Long queue before start. |
| A baseline + B weighted | skin-cancer-train v2 | 9151532 (phase5-kaggle) | T4 | 13 each (early stop, best at 8) | ~9 min per run (41 s/epoch) | Results in runs/exp_a_baseline, runs/exp_b_weighted. |

## Phase 6: Evaluation
- [x] 6.1 preds  - [x] 6.2 metrics  - [x] 6.3 plots  - [x] 6.4 dummy baseline
- [x] 6.5 (opt) mel threshold  - [x] 6.6 test run (once!)  - [x] 6.7 error analysis

Done 2026-12-15 (`src/evaluate.py`, `tests/test_evaluate.py`, cells in `notebooks/02_results.ipynb`). The test set was scored
once for A and B (6.6). Do not score it again.

## Phase 7: Grad-CAM
- [x] 7.1 explain()  - [x] 7.2 overlay  - [x] 7.3 grid  - [x] 7.4 shortcut check

Done 2026-12-15 (`src/gradcam.py`, `tests/test_gradcam.py`, `notebooks/03_gradcam.ipynb`, figures in `docs/figures/`). Run A, val images.

## Phase 8: Demo
- [x] 8.1 app  - [x] 8.2 UI  - [x] 8.3 examples  - [x] 8.4 disclaimer  - [ ] 8.5 (opt) HF Spaces

Done 2026-12-15 (`app/app.py`, `scripts/make_examples.py`, `tests/test_app.py`, 35 tests pass). Checked against the running server: all 7
examples return top-3 labels plus a heatmap; `explain()` takes 0.47 s per image on CPU.

## Phase 9: Go further (optional)
- [ ] 9.1 metadata fusion  - [ ] 9.2 TTA  - [ ] 9.3 ISIC comparison  - [ ] 9.4 other

## Phase 10: Write-up
- [x] 10.1 README  - [x] 10.2 limitations  - [x] 10.3 resume line  - [x] 10.4 clean-up

Done 2026-12-15. 10.4: `pytest` 35 passed; `download_data` (skips), `make_splits` (refuses without --force), local `--fast-dev-run`,
`evaluate` and `app/app.py` verified. Phase 9 not done (optional). Demo GIF not recorded; the README says how to run the demo.

Resume line (numbers from the test split, see D19/D22; do not claim class weighting helped):
*"Fine-tuned an EfficientNet-B0 on 10,015 skin-lesion images (HAM10000) with a leakage-safe lesion-level split, reaching 0.71 balanced
accuracy on held-out test data; a validation-tuned decision threshold raised melanoma recall from 71% to 79%. Added Grad-CAM explanations
and a Gradio demo."*

---

## Results log

| Run | Split | Acc | Bal-Acc | Macro-F1 | Mel recall | Notes |
|---|---|---|---|---|---|---|
| Dummy (always nv) | val | 0.664 | 0.143 | 0.114 | 0.00 | test row to follow in 6.6 |
| Dummy (always nv) | test | 0.668 | 0.143 | 0.114 | 0.00 | |
| A baseline | val | 0.814 | 0.652 | 0.679 | 0.72 | best epoch 8 (val bal-acc) |
| B weighted | val | 0.771 | 0.709 | 0.669 | 0.72 | best epoch 8 (val bal-acc) |
| A baseline | test | 0.802 | 0.709 | 0.707 | 0.713 | scored once, 2026-12-15. mel precision 0.49 |
| A + mel threshold 0.212 | test | 0.777 | 0.686 | 0.686 | 0.790 | threshold chosen on val; mel precision 0.42 |
| B weighted | test | 0.740 | 0.685 | 0.634 | 0.689 | scored once. mel precision 0.40 |
| B + mel threshold 0.265 | test | 0.722 | 0.684 | 0.629 | 0.790 | threshold chosen on val; mel precision 0.37 |
