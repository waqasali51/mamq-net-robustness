<div align="center">

# Can a forgery detector survive a messaging app?

**Reproducing MAMQ-Net (NeurIPS 2026) and testing two ways to make it robust to recompressed, resized photos**

[![Paper](https://img.shields.io/badge/paper-NeurIPS%202026-7b2cbf)](https://neurips.cc/virtual/2026/loc/sydney/poster/152510) [![Interactive results](https://img.shields.io/badge/%F0%9F%A4%97%20interactive%20results-Space-ffcc4d)](https://huggingface.co/spaces/waqas51/mamq-net-robustness) [![Report](https://img.shields.io/badge/report-PDF-c0392b)](report/MAMQ-Net_project_report.pdf) [![Poster](https://img.shields.io/badge/poster-A0%20PDF-211e6d)](report/MAMQ-Net_poster.pdf) [![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE) [![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)](requirements-lock.txt) [![PyTorch 2.11](https://img.shields.io/badge/pytorch-2.11-ee4c2c)](requirements-lock.txt)

<img src="figures/hero.png" alt="One test photo, clean and after downscaling and JPEG 50, with each model's predicted edit, next to F1 under that chain on the whole CASIAv1 test set" width="100%">

</div>

## In one minute

Photo-forensics networks find edited regions by reading faint noise and compression traces. Those traces are exactly what
messaging apps destroy when they shrink and recompress a photo. **MAMQ-Net** (NeurIPS 2026) is a recent
forgery-localisation network that pairs two transformer encoders with classical forensic filters (SRM, BayarConv,
NoisePrint++). Its own paper reports that its accuracy drops under heavy recompression.

We **re-implemented it around the authors' unmodified code**, trained it at a smaller scale on one GPU, and tested two
ideas aimed at that weakness, each against a control run that differs from it in that idea alone:

| | Idea | Result |
|---|---|---|
| ★ | **DQT-FiLM**: give the noise branch the JPEG quantisation tables stored in the file, so it knows *how* the image was compressed | no effect (≤ 0.02 F1); training left the layer almost unused |
| ★ | **Query consistency**: make the tamper queries of a clean and a heavily degraded copy agree, so the model *ignores* compression | invariance achieved, but F1 fell in 18 of 21 test groups |
| | **Training on degraded copies** (our controls) | F1 under the heaviest chain rose from **0.154 to 0.461** |

The reproduction is competent at its scale: clean F1 of **0.729** on CASIAv1, level with published models trained on
the same 5k images for ten times as many epochs.

> **Read more:** the [project report (PDF)](report/MAMQ-Net_project_report.pdf) · the [A0 poster](report/MAMQ-Net_poster.pdf) · the [interactive results page](https://huggingface.co/spaces/waqas51/mamq-net-robustness), with random test images and every model's prediction side by side.

## How the study works

<img src="figures/fig0_pipeline.png" alt="End-to-end study design: training data and the five variants, the MAMQ-Net model with both modifications attached, and the evaluation protocol with the planned comparisons" width="100%">

**(a) Five variants, one change at a time.** All train on the same images, with the same schedule and seed. Each idea is
measured as the difference between two runs that share everything else:

| Variant | What it adds | Isolates | Config |
|---|---|---|---|
| **A** | the paper's recipe, unchanged | reference | [`A_baseline.yaml`](configs/A_baseline.yaml) |
| **B** | training augmentation matched to the attacks: rescale ×0.5–1 (p 0.4), JPEG quality 50–100 (p 0.6) | B − A | [`B_strongaug.yaml`](configs/B_strongaug.yaml) |
| **C0** | B + a heavily degraded second copy of every image (×0.5–0.8, JPEG 45–60), both supervised | C0 − B | [`C0_pairedctrl.yaml`](configs/C0_pairedctrl.yaml) |
| **C** ★ | C0 + the query consistency loss (cosine, batch-centred, stop-gradient, weight 0.5) | C − C0 | [`C_consistency.yaml`](configs/C_consistency.yaml) |
| **D** ★ | B + DQT-FiLM on the noise branch (zero-initialised, so it starts identical to B) | D − B | [`D_dqtfilm.yaml`](configs/D_dqtfilm.yaml) |

**(b) The model** is the authors' code, vendored unmodified in [`third_party/`](third_party/UPSTREAM.md). Both modifications
attach from outside, in [`mamqx/model.py`](mamqx/model.py).

**(c) Evaluation** uses the authors' IMDL-BenCo attack and metric code, checked for exact parity by
[`tests/test_protocol.py`](tests/test_protocol.py). It covers three test sets (1,200 images), 25 conditions, per-image
F1 / IoU / AUC and paired bootstrap confidence intervals.

## Results

Pixel F1 (threshold 0.5, mean over images). *Attacks*: mean over the paper's 18 JPEG, blur and noise conditions.
*Heavy*: ×0.5 + JPEG 50, our extra stress test. **Bold**: best of our variants.

| | CASIAv1 clean | attacks | heavy | Columbia clean | attacks | heavy | COVERAGE clean | attacks | heavy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Paper (826k images, 150 epochs)* | *0.873* | *0.750* | – | *0.939* | *0.910* | – | *0.659* | *0.510* | – |
| A paper's recipe | 0.729 | 0.576 | 0.154 | **0.909** | **0.757** | 0.272 | 0.254 | 0.163 | 0.176 |
| B + degradation aug. | **0.748** | 0.621 | 0.366 | 0.790 | 0.673 | 0.320 | 0.169 | 0.177 | 0.173 |
| C0 + heavy view | 0.736 | **0.639** | **0.461** | 0.776 | 0.659 | 0.326 | **0.271** | **0.238** | **0.211** |
| C + consistency loss ★ | 0.672 | 0.574 | 0.421 | 0.678 | 0.600 | **0.337** | 0.159 | 0.160 | 0.161 |
| D B + DQT-FiLM ★ | 0.742 | 0.618 | 0.362 | 0.816 | 0.690 | 0.322 | 0.163 | 0.172 | 0.193 |

Our variants train on 5k images for 15 epochs, so the paper row is a reference, not a target. What each change did on
its own, with 95% intervals:

<img src="figures/fig7_effect_matrix.png" alt="Effect matrix: mean per-image change in F1 for each change (B−A, C0−B, C−C0, D−B), test set and attack group; coloured cells have a 95% interval excluding zero" width="100%">

### What we learned

1. **The reproduction is faithful and competent at its scale.** The remaining gap to the paper reflects 161× less data
   and a tenth of the epochs, not the method.
2. **Training on degraded images made the model robust.** Augmentation (B) and a supervised heavy copy (C0) together
   tripled F1 under the heaviest chain on CASIAv1.
3. **Robustness has a price.** Every robustness variant lost 0.09–0.23 clean F1 on Columbia, whose splices are uncompressed.
4. **Neither proposed modification beat its control.** DQT-FiLM went unused. The consistency loss worked as designed
   but cost accuracy.
5. **Controls changed the verdict.** Against B, the consistency loss looked like a +0.06 gain. The C0 control showed
   that the gain came from the extra degraded copy.

**Limits.** Each variant is one training run (seed 42). The study runs at small scale, the loss weight and FiLM learning
rate are untuned, and NIST16 is omitted because it needs a licence.

## Fair comparison with the paper

The paper trained on Protocol-CAT (826,556 images, 150 epochs, two RTX 4090s). We had **one RTX 5080 (16 GB)** and about
a day, so every variant trains on **CASIAv2 only (5,123 images) for 15 epochs**. Training scale is the only intended
difference; everything that decides what a number means is the authors' own.

| | Paper | This study | How it is checked |
|---|---|---|---|
| Model code | official repo | the same code, vendored unmodified (commit 4915518) | [`third_party/UPSTREAM.md`](third_party/UPSTREAM.md) |
| Pretrained weights | MiT-B3 ImageNet, NoisePrint++ (TruFor) | the same; strict loading plus a per-tensor check | `scripts/convert_mit.py`, `MAMQX._check_backbones` |
| Loss, optimiser, LR schedule, batch 32, 512 px | authors' script | the same (batch 32 = 4 × 8 accumulation; bf16) | `configs/A_baseline.yaml` |
| **Training data / epochs** | **Protocol-CAT 826k / 150** | **CASIAv2 5.1k / 15** | the one deliberate difference |
| Test pipeline, metrics, attacks | IMDL-BenCo | identical tensors and scores | `tests/test_protocol.py` |
| Scale test (paper Table 13) | procedure not stated | resize by the factor, then 512 | **not comparable**; used only between our variants |
| Test sets | CASIAv1, Columbia, COVERAGE, NIST16 | the first three | NIST16 needs registration |

Results are read on three levels:
- **between our variants**, which is where the claims come from;
- **against published models trained on the same data** (IMDL-BenCo Protocol-MVSS: TruFor, IML-ViT, CAT-Net, MVSS-Net);
- **against the paper through retention** (attacked F1 ÷ clean F1), which does not depend on scale.

<details>
<summary>Protocol notes</summary>

- The noise attack's parameter is a *variance* in the authors' code (albumentations `GaussNoise(var_limit)`), although
  the paper's text calls it a standard deviation; we follow the code, which produced the paper's numbers.
- The two social-media chains (downscale → JPEG → restore) are our extra stress test aimed at the paper's Appendix M
  limitation, reported separately from the paper's protocol.
- COVERAGE ships 9 masks at the wrong size; they are resized to their images (nearest neighbour).
- Columbia comes from a Kaggle mirror of the official release, because the official server refused automated downloads.
- The final epoch is always the reported model: no test data is used for model selection.
</details>

## Reproduce

Commands are for Windows (Git Bash or PowerShell); on Linux use `.venv/bin/python`. Run everything from the repository root.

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

# 3. train the five variants (resumable; each run starts from a frozen code snapshot; ~11 GPU-hours on an RTX 5080)
.venv/Scripts/python.exe scripts/run_queue.py configs/A_baseline.yaml configs/B_strongaug.yaml \
    configs/C0_pairedctrl.yaml configs/C_consistency.yaml configs/D_dqtfilm.yaml
#    detached: .venv/Scripts/python.exe scripts/launch_detached.py logs/queue.log scripts/run_queue.py configs/...

# 4. check parity with IMDL-BenCo, evaluate (25 conditions x 3 test sets), tables and figures
.venv/Scripts/python.exe tests/test_protocol.py
.venv/Scripts/python.exe -m mamqx.evaluate --runs A_baseline B_strongaug C0_pairedctrl C_consistency D_dqtfilm
.venv/Scripts/python.exe scripts/make_figures.py
.venv/Scripts/python.exe scripts/make_pipeline.py          # the study diagram
.venv/Scripts/python.exe scripts/diagnose_queries.py --run C_consistency
.venv/Scripts/python.exe scripts/diagnose_film.py

# 5. galleries, README banner, interactive results page, local demo
.venv/Scripts/python.exe scripts/make_gallery.py
.venv/Scripts/python.exe scripts/make_hero.py
.venv/Scripts/python.exe scripts/make_gallery.py --per-dataset 10 --side 256 --out build/space_gallery \
    --conds clean jpeg70 jpeg50 blur11 noise23 social social_heavy
.venv/Scripts/python.exe scripts/build_space.py            # then: hf upload <user>/<space> build/space . --repo-type space
.venv/Scripts/python.exe scripts/export_demo_weights.py A_baseline B_strongaug C0_pairedctrl C_consistency D_dqtfilm
.venv/Scripts/python.exe demo/app.py                       # Gradio, http://127.0.0.1:7860

# 6. report and poster (PDF printing uses headless Edge or Chrome; run from PowerShell/cmd)
.venv/Scripts/python.exe scripts/build_paper_report.py
.venv/Scripts/python.exe scripts/build_pdf.py --site build/paper_report --out report/MAMQ-Net_project_report.pdf
.venv/Scripts/python.exe scripts/build_poster.py
.venv/Scripts/python.exe scripts/build_pdf.py --site build/poster --out report/MAMQ-Net_poster.pdf
#    web report and Word export: scripts/build_report.py, scripts/build_docx.py, scripts/build_pdf.py
#    evidence package: scripts/build_submission.py --paper <paper.pdf>   (-> build/submission/)
```

**COVERAGE** is only on the authors' OneDrive ([folder](https://1drv.ms/f/s!AggVhXcCj1FLhUUyUrqSpV_yI_GH)).
Download the folder as a zip into `data/raw/` and rerun `scripts/prepare_data.py coverage`.

## Repository layout

```
mamqx/                 study code (imports the upstream model; never edits it)
  model.py             wrapper: backbone-weight check, query/edge hooks, fp32 loss, DQT-FiLM
  data.py              IMDL-BenCo-identical pipeline, variant augmentations, paired views, DQT extraction
  degrade.py           real JPEG (libjpeg, tables kept), rescale, blur, noise; the 25 test conditions
  metrics.py           per-image pixel F1 / IoU (IMDL-BenCo "origin" mode) and exact per-image AUC
  train.py, evaluate.py, infer.py
configs/               one YAML per variant (all keys explicit)
tests/                 parity checks against the authors' IMDL-BenCo evaluation
scripts/               downloads, weight conversion, data prep, training queue, figures, report/poster/Space builders
third_party/MAMQ-Net/  official code, vendored unmodified at commit 4915518 (MIT)
data_lists/            the exact image/mask pairs used (relative paths)
results/               per-image metrics (CSV), tables, paper and Protocol-MVSS reference numbers
figures/               every figure (PNG + SVG)
report/                project report (paper/) and poster (poster/) sources and PDFs; web report; fonts (OFL)
space/                 the interactive results page (static Hugging Face Space)
demo/                  local Gradio demo; weights are exported to demo/weights (git-ignored)
```

<details>
<summary>Implementation notes: deviations and traps found</summary>

- **Backbone weights.** Upstream loads MiT-B3 with `strict=False`, so a checkpoint in the wrong key layout loads
  nothing and raises no error. `scripts/convert_mit.py` remaps the OpenMMLab checkpoint and loads it strictly, and
  `MAMQX` re-checks every tensor of both encoders.
- **NoisePrint++** comes from the official TruFor weights (`dncnn.*`), loaded strictly. Upstream freezes its
  parameters, but `model.train()` still updates its BatchNorm statistics; kept for faithfulness.
- **Windows.** IMDL-BenCo hard-codes NCCL, so `mamqx/train.py` is a single-process loop with the same optimiser and
  schedule (timm AdamW, no weight decay on biases and norms; linear warm-up, then cosine 1e-4 → 5e-7).
- **Precision.** bf16 autocast (fp16 is about 30% slower on this GPU); the Dice losses run in fp32 outside autocast.
- **Batch.** 32 as in the paper (4 × 8 accumulation; 8 at 512 px does not fit in 16 GB). C0 and C use 2 pairs × 16
  steps, so every variant takes the same number of optimiser steps.
- **JPEG.** All JPEG in training and testing is a real libjpeg encode/decode, so the quantisation tables always match
  the image. Never-compressed images get all-zero tables with flag 0.
- **Metrics.** Pixel F1 and IoU at 0.5 per image, averaged (IMDL-BenCo "origin" mode, as in the paper); AUC is the
  per-image pixel ROC-AUC; masks compared at 512×512.
</details>

## Citation

The method is the authors'; please cite their paper. If this reproduction or its controls are useful, cite it via
[`CITATION.cff`](CITATION.cff).

```bibtex
@inproceedings{jia2026mamqnet,
  title     = {{MAMQ-Net}: Robust Image Forgery Localization via Complementary Tampering Features and
               Multi-level Tamper-aware Queries Aggregation},
  author    = {Jia, M. and Zhang, Z. and Zhang, J. and Wang, S. and Kou, F. and Shi, L. and Niu, S. and Pei, J.},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

## Licences and acknowledgements

The study code is MIT-licensed ([`LICENSE`](LICENSE)), and so is the upstream MAMQ-Net code. The NoisePrint++ weights
come from TruFor (non-commercial research use) and are **not redistributed**; nor are trained checkpoints or the
datasets (CASIA, Columbia, COVERAGE), which keep their own terms. The figures show a few test images for illustration
only. The evaluation builds on [IMDL-BenCo](https://github.com/scu-zjz/IMDLBenCo). Fonts: Libre Franklin and
Source Serif 4 (SIL OFL).

This work was carried out as a semester project for *Special Topics in Computer Vision (AI802)*, Department of
Creative Technologies, Air University.
