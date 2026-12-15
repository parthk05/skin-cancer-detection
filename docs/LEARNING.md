# Learning Map

The ML concepts this project teaches, by phase. For each one: understand it, use it, and be
able to explain it in an interview.

| Phase | Concepts | Self-check question |
|---|---|---|
| 1 EDA | class imbalance, label distribution, metadata, near-duplicates | Why does a model that always says "mole" get about 67% accuracy? |
| 2 Split | train/val/test roles, data leakage, grouped & stratified splits | What exactly would leak if photos of one lesion were in both train and test? |
| 3 Data | tensors (C,H,W), normalisation, augmentation, Dataset/DataLoader, batching | Why do we augment train but not val/test? |
| 4 Model | transfer learning, feature extractor vs head, logits, softmax, cross-entropy, backprop, AdamW, LR schedule, train/eval mode | What does the pretrained backbone already "know", and what does fine-tuning change? |
| 4 Imbalance | class weights, how weights change the gradient | What happens to the loss when a weighted model misclassifies a `df` image vs an `nv` image? |
| 5 Experiments | controlled comparison, learning curves, overfitting, early stopping | Why change only one thing between Exp A and Exp B? |
| 6 Evaluation | confusion matrix, precision, recall (sensitivity), specificity, F1, balanced accuracy, ROC-AUC, thresholds | In cancer screening, why is a missed melanoma worse than a false alarm? |
| 7 Grad-CAM | feature maps, gradients with respect to activations, saliency limits, shortcut learning | Does a heatmap on the lesion prove the model is right? |
| 8 Demo | inference vs training, preprocessing parity, model serialisation | What breaks if the demo resizes images differently from training? |
| 9 Further | multimodal fusion, TTA, model capacity, cross-validation | Why might `localization` help predict the class? |

## Recommended reading (short)
- PyTorch "Training a Classifier" tutorial, for the shape of a training loop.
- timm docs: `create_model` and fine-tuning.
- scikit-learn user guide: Metrics → classification metrics (balanced accuracy, confusion matrix).
- Grad-CAM paper (Selvaraju et al., 2017), sections 1–3.
- Tschandl et al., 2018: the HAM10000 dataset paper.

---

## Notes & Q&A log
<!-- Add questions, answers and "aha" moments here as you go. -->

### Phase 0: environment
- **Virtual environment:** a private folder of packages for one project, so upgrades elsewhere can't break it.
- **Pinned versions:** `torch==2.15.0` means a reinstall gives the same library, so results stay comparable.
- **Seeds:** training uses randomness (weight init, shuffling, augmentation). A fixed seed makes runs
  repeatable, which matters when comparing Exp A with Exp B. GPU runs can still differ slightly.
- **Self-check:** why is the class order defined in only one place?

### Phase 1: exploring the data
- **Class imbalance:** 67% of images are moles, so accuracy rewards ignoring rare classes.
- **Images vs lesions:** photos of one lesion are near-copies, so they are not independent samples.
- **Label leakage from metadata:** a column that depends on the answer (`dx_type`) makes a model
  look good in testing and be useless in real use.
- **Self-check:** why could ruler marks or dark corners make a model look better than it is?

### Phase 2: splitting
- **Train** fits the weights. **Validation** guides choices (best epoch, settings). **Test** gives one
  final, unbiased score. Choosing by test score turns it into a second validation set.
- **Grouped split:** all photos of a lesion stay together (here 36.1% of test images would have leaked).
- **Stratified split:** each set keeps the same class mix.
- **Self-check:** with only 11 `df` lesions in test, how much does one mistake move `df` recall?

### Phase 3: preparing images
- **Tensor:** an image becomes numbers shaped (channels, height, width) = (3, 224, 224).
- **Normalisation:** subtract ImageNet's mean and divide by its std, matching what the pretrained
  weights saw.
- **Augmentation:** random flips, rotations and brightness changes on *train only*. A lesion has no
  "up", so flips keep the label true. Val/test stay fixed so scores are comparable.
- **Dataset vs DataLoader:** the Dataset returns one example; the DataLoader shuffles and batches.
- **Self-check:** why would a strong hue change be a bad augmentation here?

### Phase 4: model and training
- **Transfer learning:** the pretrained layers already detect edges, colours and textures. We replace
  only the 1000-class head with a 7-class one, then fine-tune everything.
- **Logits → softmax → cross-entropy:** raw scores become probabilities; the loss is high when the
  true class gets a low probability. An unsure 7-class model scores about ln(7) = 1.95, a useful
  sanity check (ours started at 5.4 because of the head's initial weights).
- **One training step:** forward → loss → `backward()` (gradients) → `step()` (update weights).
- **Learning rate schedule:** start small (warm-up), then decay along a cosine curve.
- **`model.train()` vs `model.eval()`:** dropout and batch-norm behave differently in each.
- **Checkpoints:** `best.pt` is for evaluation and the demo; `last.pt` also stores the optimiser so
  training can resume.
- **Self-check:** why is early stopping based on validation and not on training loss?

### Phase 6: evaluation
- **Confusion matrix:** rows are the true class, columns the prediction. The diagonal of the row-normalised
  version is each class's recall. Read a row to see where one class's errors go.
- **Precision vs recall:** recall = of the real melanomas, how many we caught. Precision = of the images we
  called melanoma, how many really were. Weighting trades precision for recall on the rare classes.
- **Balanced accuracy vs accuracy:** "always nv" scores 66% accuracy but 14% balanced accuracy.
- **ROC-AUC (one-vs-rest):** how well the probability of class k ranks k above everything else, independent of
  any threshold. It can stay high while recall at the argmax threshold is poor.
- **Same pixels in train and eval:** re-compressed JPEGs moved val balanced accuracy by about 3 points (D17).
  Small classes make balanced accuracy noisy.
- **Operating point:** a threshold on p(mel) trades precision for recall without retraining. Choose it on val, freeze it,
  then report it on test.
- **Val vs test disagreement:** B won on val and lost on test. With small classes and one seed, differences of a few
  points are noise, so don't pick a winner from one split.
- **Self-check:** B moved mel errors from nv to bkl, so mel recall did not change. Why does weighting by class
  frequency not help separate mel from its look-alikes?

### Phase 7: Grad-CAM
- **How it works:** take the last conv feature maps, weight each map by the average gradient of the class score with respect to it,
  sum them and keep the positive part. The 7x7 result is upsampled over the image.
- **What it can and cannot tell you:** it shows where evidence came from, not why. It is coarse, and a centred heatmap
  is partly expected because HAM10000 lesions are centred.
- **Shortcut learning:** a model can be right for the wrong reasons (rulers, ink, vignette). We measured edge-heat share
  (0.12-0.34 vs 0.64 for uniform) and saw none on this sample, which is weak evidence of absence.
- **Errors vs attention:** the wrong predictions still looked at the lesion, so the errors are ambiguity (mel vs nv/bkl), not distraction.
- **Self-check:** why do we pick the examples at random with a fixed seed instead of choosing nice-looking ones?

### Phase 8: demo
- **Train/serve parity:** the demo must preprocess exactly like evaluation. Reusing `explain()` and the val transform means there is
  one code path, so the demo cannot drift from the reported metrics.
- **Load once:** the model is loaded at startup and closed over by the handler, not reloaded per request.
- **Honest examples:** random examples include wrong answers, which is what a user should see.
- **Self-check:** why does an unsure prediction (e.g. mel at 0.32) matter more for a screening-style tool than the top label alone?
