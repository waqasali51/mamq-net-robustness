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
| **C** Query consistency | B, plus a heavily degraded second view of every sample (rescale ×0.5–0.8, then JPEG QF 45–60). A cosine consistency loss (weight 0.5) ties its tamper-aware query embeddings Q1–Q4 to those of the first view (stop-gradient), after both are centred by the mean of the paired mini-batch. Without centring the loss is degenerate: queries of different images are already more alike than two views of one image (`scripts/diagnose_queries.py`). A first version centred by a running mean instead; the network exploited the mean's lag and its queries collapsed (`runs/_C_consistency_emacentre_collapsed`, `results/tables/query_diagnosis_C_emacentre_collapsed.md`) | `configs/C_consistency.yaml` |
| **C0** Control for C | C without the consistency loss: the same paired views, both supervised. Separates the loss from the extra supervision | `configs/C0_pairedctrl.yaml` |
| **D** DQT-FiLM | B, with the JPEG quantisation tables (the DQT header) fed through an MLP that applies FiLM to the noise branch (MNFM output and the noise features at all four stages). Zero-initialised, so it starts out identical to B. First planned on top of C (`configs/unrun/D_on_C.yaml`, not run); moved to B because C trailed B in training, so B vs D isolates FiLM on the strongest base | `configs/D_dqtfilm.yaml` |

## Report, poster and demo

- **Project report (PDF)**: [`report/MAMQ-Net_project_report.pdf`](report/MAMQ-Net_project_report.pdf), 15 A4 pages: the paper and its method, the implementation, the two modifications and their controls, the recomputed results, the findings and appendices. Source: `report/paper/template.html`, built by `scripts/build_paper_report.py`.
- **Poster (A0 PDF)**: [`report/MAMQ-Net_poster.pdf`](report/MAMQ-Net_poster.pdf), the whole study on one page. Source: `report/poster/template.html`, built by `scripts/build_poster.py`.
- **Web report**: an interactive companion (`report/site/index.html` after building, plus Word and PDF exports), generated from `report/content.html` and the result tables.
- **Interactive results**: [huggingface.co/spaces/waqas51/mamq-net-robustness](https://huggingface.co/spaces/waqas51/mamq-net-robustness), a static page with random test images side by side for every variant, the effect of each change with 95% intervals, and F1 against attack strength. Built by `scripts/build_space.py` from `space/`.
- **Live demo (local)**: `demo/app.py` (Gradio) runs any two variants on an uploaded image under a chosen attack. Hugging Face hosts Gradio Spaces only on paid accounts; `scripts/build_gradio_space.py` packages it for one.

Results are in [`results/`](results/) and figures in [`figures/`](figures/).

## Comparing with the paper: what is matched and what is not

The paper's model was trained on Protocol-CAT (826,556 images, 150 epochs, two RTX 4090s). This study
had about 12 hours on **one RTX 5080 (16 GB)**, so every variant trains on **CASIAv2 only (5,123
tampered images, corrected masks) for 15 epochs**. Training scale is the only intended difference;
everything that decides what a number means is the authors' own:

| | Paper | This study | How it is checked |
|---|---|---|---|
| Model code | official repo | the same code, vendored unmodified (commit 4915518) | `third_party/UPSTREAM.md` |
| Pretrained weights | MiT-B3 ImageNet, Noiseprint++ (TruFor) | the same; strict loading plus a per-tensor check | `scripts/convert_mit.py`, `MAMQX._check_backbones` |
| Loss, optimiser, LR schedule, batch size 32, 512 px | authors' script | the same (batch 32 via 4 × 8 accumulation; bf16) | `configs/A_baseline.yaml` |
| Training augmentation (variant A) | IMDLBenCo defaults | IMDLBenCo's own transforms | `mamqx/data.py` |
| **Training data / epochs** | **Protocol-CAT 826k / 150** | **CASIAv2 5.1k / 15** | the one deliberate difference |
| Test pipeline (resize to 512, mask binarisation) | IMDLBenCo `--if_resizing` | identical tensors | `tests/test_protocol.py` |
| Metrics | IMDLBenCo PixelF1/IOU/AUC, threshold 0.5, "origin" mode, mean over images, fp32 | the same evaluator classes, fp32 | `mamqx/metrics.py`, `tests/test_protocol.py` |
| Robustness attacks | IMDLBenCo wrappers: JPEG QF 100–50, blur k 3–23, noise 3–23 | identical outputs | `tests/test_protocol.py` |
| Scale test (Table 13) | factors 0.5–1.5, procedure not stated | resize by the factor (OpenCV bilinear), then the standard 512 resize | **not comparable**: at ×0.5 our model scores 0.64 on CASIAv1 against the paper's 0.42, so the procedures differ; scale is compared only between our variants |
| Test sets | CASIAv1, Columbia, COVERAGE, NIST16 | CASIAv1 (920), Columbia (180), COVERAGE (100) | NIST16 needs registration, so it is omitted |

Because the training scale differs, results are read on three levels, each a fair comparison of its own kind:

1. **Variants against each other (the study's claims).** All five variants share data, schedule, seed and
   evaluation, so their differences are attributable to the changes. Gains carry per-image paired 95%
   bootstrap CIs.
2. **Against published models trained on the same data.** IMDL-BenCo's Protocol-MVSS trains on CASIAv2
   only and tests with the same evaluator (TruFor, IML-ViT, CAT-Net, MVSS-Net; 150–200 epochs). This shows
   whether our 15-epoch baseline is a competent model at this data scale.
3. **Against the paper, without matching scale.** Absolute numbers sit next to the paper's in its own
   table formats (Tables 1, 11–13), but they are not expected to match. The scale-free quantity is
   **retention**, attacked F1 / clean F1: the share of clean accuracy a model keeps under each attack.

Notes on the protocol: the noise attack's parameter is a *variance* in the authors' code
(albumentations `GaussNoise(var_limit)`), although the paper's text calls it a standard deviation. Its
σ is therefore 1.7–4.8 grey levels, and we follow the code, since the code produced the paper's numbers.
Our two "social-media" chains (down-scale, then JPEG, then back up) are an extra stress test aimed at
the paper's Appendix M limitation. They are reported separately and are not part of the paper protocol.
COVERAGE ships 9 masks at the wrong size; they are resized to their images (nearest neighbour).
Columbia comes from a Kaggle mirror of the official release, because the official server refused automated downloads.
The final epoch is always the reported model: no test data is used for model selection.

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
    configs/A_baseline.yaml configs/B_strongaug.yaml configs/C_consistency.yaml configs/D_dqtfilm.yaml \
    configs/C0_pairedctrl.yaml
#    (or run it in the foreground: .venv/Scripts/python.exe scripts/run_queue.py configs/*.yaml)

# 4. check the evaluation reproduces IMDLBenCo exactly, evaluate (25 conditions x 3 test sets), build figures/tables
.venv/Scripts/python.exe tests/test_protocol.py
.venv/Scripts/python.exe -m mamqx.evaluate --runs A_baseline B_strongaug C_consistency D_dqtfilm C0_pairedctrl
.venv/Scripts/python.exe scripts/make_figures.py
.venv/Scripts/python.exe scripts/diagnose_queries.py --run C_consistency
.venv/Scripts/python.exe scripts/diagnose_film.py

# 5. report (web, Word, PDF), interactive results page and local demo
.venv/Scripts/python.exe scripts/make_gallery.py
.venv/Scripts/python.exe scripts/build_report.py
.venv/Scripts/python.exe scripts/build_docx.py
.venv/Scripts/python.exe scripts/build_pdf.py        # run from PowerShell/cmd (headless Edge or Chrome)
.venv/Scripts/python.exe scripts/make_gallery.py --per-dataset 10 --side 256 --out build/space_gallery \
    --conds clean jpeg70 jpeg50 blur11 noise23 social social_heavy
.venv/Scripts/python.exe scripts/build_space.py      # then: hf upload <user>/<space> build/space . --repo-type space
.venv/Scripts/python.exe scripts/export_demo_weights.py A_baseline B_strongaug C0_pairedctrl C_consistency D_dqtfilm
.venv/Scripts/python.exe demo/app.py                 # http://127.0.0.1:7860

# 6. submission: project report and poster (PDF), and the evidence package
.venv/Scripts/python.exe scripts/make_schematic.py   # architecture sketch (web report history)
.venv/Scripts/python.exe scripts/make_pipeline.py    # Figure 1: the study end to end
.venv/Scripts/python.exe scripts/build_paper_report.py
.venv/Scripts/python.exe scripts/build_pdf.py --site build/paper_report --out report/MAMQ-Net_project_report.pdf
.venv/Scripts/python.exe scripts/build_poster.py
.venv/Scripts/python.exe scripts/build_pdf.py --site build/poster --out report/MAMQ-Net_poster.pdf
.venv/Scripts/python.exe scripts/build_submission.py --paper paper/MAMQ-Net_NeurIPS2026.pdf   # -> build/submission/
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
  infer.py             load a checkpoint and predict a mask with the evaluation pipeline (used by the demo)
configs/               one YAML per variant (all keys explicit)
tests/                 parity checks against the authors' IMDLBenCo evaluation
scripts/               download, weight conversion, data prep, queue/launcher, figures, report/Space/demo builders
third_party/MAMQ-Net/  official code, vendored unmodified at commit 4915518 (MIT)
data_lists/            the exact image/mask pairs used (relative paths)
results/               per-image metrics (CSV), tables (results/tables), paper and Protocol-MVSS reference numbers
figures/               all report figures (PNG + SVG)
report/                project report (paper/) and poster (poster/) sources and their PDFs; the web report
                       (content.html, template.html); self-hosted fonts (fonts/, OFL)
space/                 the interactive results page (Hugging Face static Space) template and text
demo/                  local Gradio demo (app.py, example images); weights exported to demo/weights (git-ignored)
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
  fit in 16 GB at 512 px, see `scripts/bench_speed.py`). C0 and C use 2 pairs × 16 steps, so the
  number of samples and optimiser steps per epoch matches A and B.
- **JPEG.** Test-time and training JPEG is a real libjpeg encode/decode (PIL), so the quantisation
  tables are known. A sample's DQT descriptor is the tables of the most recent JPEG encode in its
  history (all zeros with flag 0 for never-compressed images).
- **Metrics.** Pixel-F1 and IoU at threshold 0.5 are computed per image and averaged (IMDLBenCo
  "origin" mode, as in the paper). AUC is the per-image pixel ROC-AUC. Masks are compared at 512×512.

## Licenses

Study code: MIT. Upstream MAMQ-Net: MIT. Noiseprint++ weights come from TruFor (non-commercial
research use; not redistributed). The datasets keep their own terms and are not redistributed.
