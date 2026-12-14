# Kaggle Runbook (GPU work)

All GPU work (Phase 5 training, Phase 9 experiments, and optionally Phase 6 test evaluation)
runs on **Kaggle Notebooks**. Code is written and debugged locally on CPU, then run on Kaggle
without changes. Only the config paths differ.

## 1. Workflow overview

```
 Local (CPU)                      GitHub                     Kaggle Notebook (GPU)
 ───────────                      ──────                     ─────────────────────
 write code + tests  ──git push──▶  repo  ──git clone──▶  /kaggle/working/skin-cancer-detection
 --fast-dev-run OK                                         python -m src.train --config configs/kaggle/*.yaml
                                                                     │
 runs/<name>/  ◀──── kaggle kernels output (or download) ────  /kaggle/working/runs/<name>/
 evaluate, Grad-CAM, Gradio demo (CPU)
```

## 2. One-time setup

| Step | Task |
|---|---|
| K.1 | Create a Kaggle account and **verify your phone number**. Without this you get no GPU and no internet inside notebooks. |
| K.2 | Account → Settings → API → *Create New Token* → save the token to `%USERPROFILE%\.kaggle\access_token` (or the older `kaggle.json` file). Never commit it. |
| K.3 | Push this repo to GitHub. With a **public** repo, a plain `git clone` works. With a **private** repo, store a GitHub token in Kaggle *Add-ons → Secrets* as `GITHUB_TOKEN` and clone with it. |
| K.4 | Create the notebook `skin-cancer-train` with Accelerator **GPU T4 x2** (or P100), Internet **On**, and the input dataset **`kmader/skin-cancer-mnist-ham10000`** added |

## 3. Paths on Kaggle

| What | Path |
|---|---|
| Metadata | `/kaggle/input/skin-cancer-mnist-ham10000/HAM10000_metadata.csv` |
| Images | `/kaggle/input/skin-cancer-mnist-ham10000/HAM10000_images_part_1/`, `..._part_2/` |
| Code | `/kaggle/working/skin-cancer-detection/` |
| Outputs | `/kaggle/working/runs/<run_name>/` (saved with the notebook version) |

⚠️ This Kaggle dataset **also contains lowercase duplicate folders** (`ham10000_images_part_1/2`).
`build_image_index` must index by `image_id` and **ignore duplicates**, then assert exactly
10,015 unique images. (On Windows, folder names ignore case, so the local download shows only
one copy, about 2.8 GB. Check the Kaggle mount in step 5.4.)

`/kaggle/input` is read-only. `/kaggle/working` holds about 20 GB and is the only place whose
contents are kept.

## 4. Notebook template (`notebooks/kaggle_train.ipynb`)

```python
# Cell 1: get code
!git clone https://github.com/<you>/skin-cancer-detection.git
%cd skin-cancer-detection
!git log --oneline -1            # record which commit this run used

# Cell 2: deps (torch/torchvision/timm/sklearn are preinstalled on Kaggle)
!pip install -q grad-cam pyyaml

# Cell 3: sanity (note these versions in PROGRESS.md)
import torch, timm; print(torch.__version__, timm.__version__)
print(torch.cuda.is_available(), torch.cuda.get_device_name(0))
!python -m pytest -q tests/test_split.py

# Cell 4: train (one run per notebook version keeps things clean)
!python -m src.train --config configs/kaggle/weighted.yaml

# Results are already in /kaggle/working/runs/ (output_dir in configs/kaggle/env.yaml)
!ls -lh /kaggle/working/runs/*
```

**Resuming a cut-off run:** a new session starts with an empty `/kaggle/working`. Attach the
earlier notebook version's output as an input, copy its run folder to
`/kaggle/working/runs/<run_name>/`, then add `--resume`.

## 5. Running a training job

- **Interactive session:** good for a short smoke test (1 epoch). The run stops if the browser
  tab is idle or closed.
- **Save Version → "Save & Run All (Commit)":** use this for real training. It runs in the
  background, keeps going after you close the browser, and stores `/kaggle/working` as the
  version's output.
- Record the notebook version number and git commit in `PROGRESS.md` for each run.

## 6. Getting results back to your PC

```powershell
kaggle kernels output <your-username>/skin-cancer-train -p runs/
```
or use *Notebook → Output → Download*. Then run evaluation, Grad-CAM and the demo locally on CPU.

## 7. Limits & how the code handles them

| Limit | Mitigation in code |
|---|---|
| About 30 GPU hours per week | EfficientNet-B0 at 224 px is roughly 1–2 min per epoch on a T4, so a 20-epoch run takes under an hour. AMP on CUDA. |
| 12 h maximum per session | Save `last.pt` every epoch; resume with `--resume` |
| Results lost if not saved | Write everything to `/kaggle/working/runs/` |
| Slower JPEG decoding of the 600×450 originals | `num_workers: 2–4` in the Kaggle configs; optionally run `scripts/preprocess.py` into `/kaggle/working` once at the start |

## 8. Keeping local and Kaggle in sync

- **Split CSVs are committed to git** (`data/splits/*.csv`, under 1 MB). Both environments use the
  exact same split, so `make_splits` does not need to run on Kaggle.
- The split CSVs store `image_id` (not absolute paths). The image folder comes from the
  config: `configs/local/*.yaml` vs `configs/kaggle/*.yaml`. Both inherit everything else from
  `configs/base.yaml`.

## 9. Optional: push notebooks from the CLI

`kaggle kernels push -p notebooks/kaggle/` with a `kernel-metadata.json`
(`"enable_gpu": true, "enable_internet": true, "dataset_sources": ["kmader/skin-cancer-mnist-ham10000"]`)
lets you start a training run without opening the browser. Set this up only after the manual
workflow works.
