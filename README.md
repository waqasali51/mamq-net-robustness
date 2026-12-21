# MAMQ-Net under post-processing: reproduction and two robustness extensions

This repo reproduces **MAMQ-Net** ([*Robust Image Forgery Localization via Complementary Tampering
Features and Multi-level Tamper-aware Queries Aggregation*](https://neurips.cc/virtual/2026/loc/sydney/poster/152510),
NeurIPS 2026; [official code](https://github.com/jmhppj/MAMQ-Net)) under a reduced, single-GPU protocol.
It then tests changes aimed at the paper's stated weakness: localisation degrades after heavy JPEG
re-encoding and social-media resizing (paper, Appendix M).

| Variant | What changes | Config |
|---|---|---|
| **A** Baseline | Upstream model and IMDLBenCo augmentations, unchanged (faithful reproduction) | `configs/A_baseline.yaml` |
| **B** Degradation training | A, with the training post-processing matched to the robustness tests: rescale ×U(0.5, 1) (p 0.4) and JPEG QF 50–100 (p 0.6), replacing JPEG QF 70–100 (p 0.2) | `configs/B_strongaug.yaml` |
| **C** Query consistency | B, plus a heavily degraded second view of every sample (rescale ×0.5–0.8, then JPEG QF 45–60). A cosine consistency loss ties its tamper-aware query embeddings Q1–Q4 to those of the first view (stop-gradient) | `configs/C_consistency.yaml` |
| **D** DQT-FiLM | C, with the JPEG quantisation tables (the DQT header) fed through an MLP that applies FiLM to the noise branch (MNFM output and the noise features at all four stages). Zero-initialised, so it starts out identical to C | `configs/D_dqtfilm.yaml` |

The report, with all tables and figures, is in [`report/`](report/). Results are in [`results/`](results/) and figures in [`figures/`](figures/).

## Scope: what is and is not reproduced

The paper trains on Protocol-CAT (826,556 images) for 150 epochs on two RTX 4090s. This study had a
12-hour budget on **one RTX 5080 (16 GB)**, so every variant trains on **CASIAv2 (5,123 tampered
images, corrected masks) for 15 epochs** at 512×512 with batch size 32. The optimiser and schedule
follow the authors' script. Absolute scores are therefore below the paper's numbers. **The
comparisons are between variants trained under the same protocol and seed**, and the final epoch is
always the reported model: test data is never used to pick a checkpoint.

Test sets are CASIAv1 (920), Columbia (180) and COVERAGE (100; 9 of its masks ship at the wrong size and are resized to their image, nearest neighbour). The paper also uses NIST16,
which needs NIST registration. Columbia comes from a Kaggle mirror of the official release, because
the official server refused automated downloads.

## Reproduce

Commands are for Windows (Git Bash or PowerShell); Linux works the same with `.venv/bin/python`.
Everything runs from the repository root.

```bash
# 1. environment (Python 3.12, CUDA 12.8 build of torch; RTX 50-series needs cu128)
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/Scripts/python.exe -r requirements.txt -c constraints.txt \
    --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
#    exact versions used: requirements-lock.txt

# 2. weights and data (~3.6 GB); COVERAGE is manual, see below
bash scripts/download.sh
.venv/Scripts/python.exe scripts/convert_mit.py pretrained/mit_b3_mmseg.pth pretrained/mit_b3.pth
.venv/Scripts/python.exe scripts/extract_np.py pretrained/TruFor_weights.zip pretrained/np++.pth
.venv/Scripts/python.exe scripts/prepare_data.py

# 3. train A-D in sequence (resumable; each run is started from a frozen code snapshot)
.venv/Scripts/python.exe scripts/launch_detached.py logs/queue.log scripts/run_queue.py \
    configs/A_baseline.yaml configs/B_strongaug.yaml configs/C_consistency.yaml configs/D_dqtfilm.yaml
#    (or run it in the foreground: .venv/Scripts/python.exe scripts/run_queue.py configs/*.yaml)

# 4. evaluate (9 conditions x 3 test sets) and build figures and tables
.venv/Scripts/python.exe -m mamqx.evaluate --runs A_baseline B_strongaug C_consistency D_dqtfilm
.venv/Scripts/python.exe scripts/make_figures.py
```

**COVERAGE** is only on the authors' OneDrive ([folder](https://1drv.ms/f/s!AggVhXcCj1FLhUUyUrqSpV_yI_GH)).
Download the folder as a zip into `data/raw/` and rerun `scripts/prepare_data.py coverage`.

## Repository layout

```
mamqx/                 study code (imports the upstream model; never edits it)
  model.py             MAMQ wrapper: backbone-weight check, query/edge hooks, fp32 loss, DQT-FiLM
  data.py              IMDLBenCo-identical pipeline + variant augmentations + paired views + DQT
  degrade.py           real JPEG (PIL/libjpeg, tables kept), rescale, blur, noise; test conditions
  metrics.py           per-image pixel F1 / IoU (IMDLBenCo "origin" mode) and exact per-image AUC
  train.py, evaluate.py
configs/               one YAML per variant (all keys explicit)
scripts/               download, weight conversion, data prep, queue/launcher, figures, speed benchmark
third_party/MAMQ-Net/  official code, vendored unmodified at commit 4915518 (MIT)
data_lists/            the exact image/mask pairs used (relative paths)
results/               per-image metrics (CSV), summary tables
figures/               all report figures (PNG + SVG)
report/                the compact report
runs/<variant>/        (git-ignored) checkpoints, train_log.csv, eval_curve.csv, code snapshot
```

## Implementation notes (deviations and traps found)

- **Backbone weights.** Upstream loads MiT-B3 weights with `strict=False`, so a checkpoint in the
  wrong key layout loads nothing and raises no error. `scripts/convert_mit.py` remaps the OpenMMLab
  checkpoint and loads it strictly, and `MAMQX` re-checks every tensor of both encoders after construction.
- **Noiseprint++** is taken from the official TruFor weights (`dncnn.*`) and loaded strictly.
  Upstream freezes its parameters, but `model.train()` still updates its BatchNorm statistics. This
  behaviour is kept for faithfulness.
- **Windows.** IMDLBenCo hard-codes NCCL, so `mamqx/train.py` is a single-process loop that
  reimplements the same optimiser and schedule (timm AdamW without weight decay on biases and norms;
  linear warm-up, then cosine 1e-4 → 5e-7).
- **Precision.** bf16 autocast is used (fp16 is about 30% slower on this GPU). The dice losses are
  computed in fp32 outside autocast with the upstream formula (upstream sums about 1M pixels inside autocast).
- **Batch.** Batch size 32 as in the paper (4 per micro-batch × 8 accumulation steps; batch 8 does not
  fit in 16 GB at 512 px, see `scripts/bench_speed.py`). C and D use 2 pairs × 16 steps, so the
  number of samples and optimiser steps per epoch matches A and B.
- **JPEG.** Test-time and training JPEG is a real libjpeg encode/decode (PIL), so the quantisation
  tables are known. A sample's DQT descriptor is the tables of the most recent JPEG encode in its
  history (all zeros with flag 0 for never-compressed images).
- **Metrics.** Pixel-F1 and IoU at threshold 0.5 are computed per image and averaged (IMDLBenCo
  "origin" mode, as in the paper). AUC is the per-image pixel ROC-AUC. Masks are compared at 512×512.

## Licenses

Study code: MIT. Upstream MAMQ-Net: MIT. Noiseprint++ weights come from TruFor (non-commercial
research use; not redistributed). The datasets keep their own terms and are not redistributed.
