# Decision Log

Format: **ID: Decision** · Date · Status · Context → Choice → Why → Alternatives considered.

---

**D1: Backbone: EfficientNet-B0 (timm, ImageNet-pretrained)** · 2026-12-15 · Accepted
- Context: Limited compute (no local GPU), and the goal is learning.
- Choice: `timm.create_model("efficientnet_b0", pretrained=True, num_classes=7)`.
- Why: about 5M params, fast to fine-tune on a free T4, strong ImageNet transfer, and it has a
  well-known Grad-CAM target layer.
- Alternatives: ResNet-50 (25M params, slower, a classic); ConvNeXt-T / EfficientNet-B3 (kept for Phase 9).

**D2: Split by lesion_id, stratified, 70/15/15, seed 42** · 2026-12-15 · Accepted
- Why: Several images per lesion → an image-level split leaks near-duplicates into test.
  Stratifying keeps rare classes (df, vasc) present in every split.
- Alternatives: 5-fold grouped CV. More reliable, but 5× the compute, so it's a Phase 9 option.

**D3: Imbalance handling: class-weighted cross-entropy** · 2026-12-15 · Accepted
- Weights = inverse training-class frequency, normalised so they sum to n_classes.
- Why: The simplest method, and the one the "X% → Y%" result measures.
- Alternatives: WeightedRandomSampler, focal loss, oversampling (Phase 9 experiments).

**D4: Model selection on validation balanced accuracy** · 2026-12-15 · Accepted
- Why: Accuracy is dominated by `nv`. Balanced accuracy = mean per-class recall = the ISIC 2018 Task 3 metric.

**D5: Compute: Kaggle Notebooks for all GPU work, local CPU for everything else** · 2026-12-15 · Accepted (confirmed by owner)
- Why: No NVIDIA GPU on the dev machine. Kaggle already hosts the dataset, gives a free T4/P100
  (about 30 GPU-h/week) and has torch and timm preinstalled.
- How: GitHub repo → `git clone` inside the Kaggle notebook → "Save & Run All" background runs →
  `kaggle kernels output` to pull the run folders back. See `KAGGLE.md`.
- Consequence: Code is config-driven (only paths differ: `configs/local` vs `configs/kaggle`) and
  supports `--fast-dev-run` and `--resume`.
- Alternatives: Google Colab (the dataset must be re-downloaded every session, and disconnects
  are more frequent).

**D8: Commit split CSVs to git; store image_id, not paths** · 2026-12-15 · Accepted
- Why: Guarantees that local and Kaggle use the identical split. Paths differ between
  environments, so they are resolved at load time from the config's `image_root`.

**D6: Plain PyTorch loop, YAML configs, CSV/JSON logging** · 2026-12-15 · Accepted
- Why: Learning-first. Every step is visible. No Lightning, Hydra, W&B or MLflow for now.

**D7: Image size 224, ImageNet normalisation, mild colour augmentation** · 2026-12-15 · Accepted
- Why: Matches the pretraining resolution and statistics. Colour is diagnostic, so there's no
  strong hue jitter.

---

**D9: Pin exact versions for local; use Kaggle's preinstalled stack there** · 2026-12-15 · Accepted
- Why: Pins make the local setup repeatable. Forcing the same torch build on Kaggle would replace
  its GPU build and waste session time.
- Consequence: Versions can differ between PC and Kaggle. Record Kaggle's torch and timm versions
  in the runs log, and check that a checkpoint trained there loads locally.

**D10: Commit the EDA notebook with its outputs; never feed `dx_type` to a model** · 2026-12-15 · Accepted
- Outputs: the plots and sample images are readable on GitHub. HAM10000 is CC BY-NC 4.0, so the
  notebook credits it. The notebook is about 3 MB.
- `dx_type`: how a diagnosis was confirmed depends on the diagnosis (all `mel` are biopsies), so
  using it as an input would leak the label.

**D11: Split with two `train_test_split` calls on the lesion table** · 2026-12-15 · Accepted
- Why: One row per lesion, stratified by `dx`, is easy to read and gives exact 70/15/15 by lesion.
  Image shares come out close (69.7 / 15.3 / 15.0) with class mix within 0.6 points.
- Alternative: `StratifiedGroupKFold` (kept for the optional cross-validation in Phase 9).
- The CSVs are frozen from now on.

**D12: Cache 256px copies; keep rotation's black corners** · 2026-12-15 · Accepted
- Cache: `scripts/preprocess.py` uses the same `Resize(256)` as val/test and saves JPEG quality 95.
  Loading is about 4x faster locally. Kaggle can use the originals or build the cache once.
- Caveat: cached and original pixels differ very slightly (JPEG re-compression).
- Black corners from `RandomRotation(20)` are left in: simple, and dermoscopy images often have
  dark borders already. Revisit if Grad-CAM shows the model looking at corners.

**D13: Small-weight init for the new output layer** · 2026-12-15 · Accepted
- Context: timm starts EfficientNet's new head with large weights (std 0.22). The untrained loss
  was 5.4 instead of about ln(7) = 1.95.
- Choice: truncated normal, std 0.02, zero bias (untrained loss 1.8). Applies to A and B alike.
- Evidence (320-image CPU debug run, 4 epochs, one seed): val bal-acc 0.24 → 0.41. Not a project result.

**D14: Compare A and B by metrics, not by validation loss** · 2026-12-15 · Accepted
- Why: B's loss is class-weighted and A's isn't, so the two loss values are on different scales.
  Model selection uses val balanced accuracy in both.

**D15: Start Kaggle runs from the PC with `scripts/kaggle_run.py`** · 2026-12-15 · Accepted
- Why: No manual notebook setup, and the settings are recorded in code. The username comes from the
  login, so it isn't in the repo. Notebooks are private.
- A and B run one after the other in one session, so they share a commit and GPU type.
- Accelerator: T4, because current PyTorch builds no longer support the P100.

**D16: Result of Exp A vs B (validation, seed 42)** · 2026-12-15 · Accepted
- Both runs: 13 epochs (early stop, patience 5), best.pt at epoch 8, Kaggle T4, commit 9151532,
  notebook skin-cancer-train v2.
- A baseline: val bal-acc 0.652, acc 0.814, mel recall 0.72. B weighted: bal-acc 0.709, acc 0.771,
  mel recall 0.72.
- Reading: weighting gives about +6 points of balanced accuracy at a cost of about 4 points of accuracy.
  Mel recall is tied at the best epoch and swings widely between epochs (167 val mel images, one seed),
  so no "X% -> Y%" claim yet. Decide on test numbers and per-class recall in Phase 6, not on this.
- Both overfit (train loss falls, val loss rises), so best.pt is chosen by val balanced accuracy.
- Possible later experiments (one change each, Phase 9): stronger regularisation, a lower LR, a weighted sampler.

**D17: Evaluate on the original images, not the 256px cache** · 2026-12-15 · Accepted
- Evidence: scoring run A's best.pt on val gave bal-acc 0.620 on `data/processed` but 0.652 on `data/raw`,
  which exactly matches the Kaggle training log (the Kaggle runs read the originals). B: 0.688 vs 0.709.
- Why it matters: the small classes (df n=24, vasc n=22) flip with a few predictions, so tiny pixel
  differences from the JPEG re-compression (D12) move balanced accuracy by about 3 points.
- Choice: `configs/local/eval.yaml` (image_root `data/raw`) is the default for `src.evaluate`. The cache stays fine
  for local debugging only. Train and evaluate on the same pixels.
- Takeaway: with val this small, differences of a point or two between runs are within noise.

**D18: What weighting changed (val, per class)** · 2026-12-15 · Accepted
- B raised recall on the rare classes (akiec 0.49 -> 0.70, bcc 0.68 -> 0.80, df 0.38 -> 0.62) and lowered it on
  nv (0.90 -> 0.81). Macro AUC fell slightly (0.955 -> 0.934), and macro-F1 is about equal (0.68 vs 0.67).
- Mel recall is tied at 0.72, but the errors moved: fewer mel -> nv (23% -> 14%), more mel -> bkl (6% -> 11%).
  The cost is precision: 112 nv images are called mel by B (mel precision 0.53 -> 0.45).
- So weighting here trades precision for recall on rare classes without separating mel from its look-alikes.
  The mel-vs-nv/bkl boundary is the hard part. Candidate next steps are in Phase 9 (threshold 6.5, TTA, bigger model).

**D19: Mel operating point, and the final A vs B test result** · 2026-12-15 · Accepted
- Mel threshold: chosen on val as the highest p(mel) cutoff with val mel recall >= 0.80 (A 0.212, B 0.265), then frozen.
  Test mel recall was 0.790 for both runs, so it transfers. Cost: mel precision 0.49 -> 0.42 (A), 0.40 -> 0.37 (B).
- Test (scored once): A baseline bal-acc 0.709, macro-F1 0.707, mel recall 0.713. B weighted bal-acc 0.685, macro-F1 0.634,
  mel recall 0.689. **B did not beat A on test**, which reverses the val ranking (D16/D18: B +6 points).
- Interpretation: with 20 to 170 test images per rare class and one seed per run, the A vs B gap is mostly noise
  (167 mel images: a 95% interval of about +/-7 points on recall). The honest conclusion is "class weighting gave no
  reliable gain here". B trades nv recall (0.87 -> 0.77) for akiec/bcc recall and lower precision.
- Resume line: do NOT claim weighting raised melanoma recall. What is supported is "a validation-tuned decision threshold raised
  test melanoma recall from 71% to 79%, at lower precision (49% -> 42%)".
- Main model for the demo (Phase 8): A baseline, because it is the best on test balanced accuracy and macro-F1. Note this is
  chosen after seeing test, so treat test numbers for A as slightly optimistic. Selection is between two models only.
- Follow-ups (Phase 9, one change each): more seeds to measure noise, TTA, a bigger backbone.

**D20: Grad-CAM design** · 2026-12-15 · Accepted
- Model: run A (`exp_a_baseline`), see D19. Images: val only, random with a fixed seed (not hand-picked, no test images).
- Target layer: `model.bn2` (the 1280x7x7 map after conv_head + BN + SiLU, which the classifier pools), not `conv_head` as the plan said,
  because the activation is part of what the classifier sees.
- `explain()` returns (overlay, probs, heatmap), a third value over the plan, so notebooks can compute statistics on the heatmap.
- Shortcut check: edge-heat share (heat outside the central 60% box; 0.64 = uniform). Result: 0.12-0.34, so no sign of border reliance on
  300 val images. This does not rule out shortcuts near the lesion. Findings are in `notebooks/03_gradcam.ipynb`.

**D21: Demo design** · 2026-12-15 · Accepted
- Model: run A (D19), loaded once on CPU from `runs/exp_a_baseline/best.pt` (override with `--run`). Weights are not in git (`*.pt` is ignored),
  so a fresh clone must copy or train one before `python app/app.py` works.
- No preprocessing of its own: the app calls `src.gradcam.explain`, which uses the same Resize(256) + CenterCrop(224) + ImageNet
  normalisation as evaluation, so the demo matches the reported numbers.
- Output is the raw argmax distribution (top 3). The val-tuned mel threshold (D19) is not applied in the demo.
- Examples: one random test image per class (seed 42), copied by `scripts/make_examples.py`. They are shown as they came; 5 of 7 are
  classified correctly (bcc -> nv and bkl -> mel are wrong), and the errors were kept on purpose.
- Disclaimer sits at the top of the page, as the project rules require.

**D22: Final outcome against the plan's targets** · 2026-12-15 · Accepted
- Balanced accuracy on test 0.709 (target >= 0.75): **not met**. Melanoma recall 0.713 (target >= 0.70): met, but not "clearly higher than the
  baseline", because the baseline is the better model (D19).
- Deliverable "melanoma recall X% -> Y% from class weighting": **not supported** by the test data. The supported claim is the val-tuned
  threshold: 71% -> 79% melanoma recall at 49% -> 42% precision.
- Phase 9 (metadata fusion, TTA, ISIC comparison, more seeds) was **not done**; it is optional. The most informative next step would be several
  seeds per model, to measure the noise behind the A-vs-B gap.
- The README reports all of this as it is, including the missed target.

<!-- Add new decisions below, e.g. results of Exp A/B, threshold choice, fusion design. -->
