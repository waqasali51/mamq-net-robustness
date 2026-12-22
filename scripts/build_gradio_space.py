"""Assemble a Gradio Hugging Face Space for the live demo in build/gradio_space/ (nothing is uploaded).
Hugging Face now hosts Gradio Spaces only on paid (PRO) accounts; the published demo is the static
Space built by scripts/build_space.py. This one is kept for a PRO account or other Gradio hosting.

Usage (repo root): python scripts/build_gradio_space.py
Needs demo/weights/*.pt (scripts/export_demo_weights.py) and results/summary.csv.
Layout: app.py at the top level, mamqx/, the vendored upstream code, weights/, examples/,
summary.csv, requirements.txt and a README.md with the Space metadata.
Publish it yourself, e.g.:  hf auth login;  hf upload <user>/<space> build/gradio_space . --repo-type space
"""
import shutil
from pathlib import Path

ROOT = Path.cwd()
assert (ROOT / "mamqx").is_dir(), "run from the repository root"
OUT = ROOT / "build" / "gradio_space"
skip = shutil.ignore_patterns("__pycache__", "*.pyc")

if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True)
shutil.copy(ROOT / "demo" / "app.py", OUT / "app.py")
shutil.copytree(ROOT / "demo" / "examples", OUT / "examples")
shutil.copytree(ROOT / "mamqx", OUT / "mamqx", ignore=skip)
up = OUT / "third_party" / "MAMQ-Net"
shutil.copytree(ROOT / "third_party" / "MAMQ-Net" / "MAMQ-Net", up / "MAMQ-Net",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "ckpt", "dataset", "*.json", "*.sh"))
shutil.copy(ROOT / "third_party" / "MAMQ-Net" / "LICENSE", up / "LICENSE")
(OUT / "weights").mkdir()
for w in sorted((ROOT / "demo" / "weights").glob("*.pt")):
    shutil.copy(w, OUT / "weights" / w.name)
shutil.copy(ROOT / "results" / "summary.csv", OUT / "summary.csv")
shutil.copy(ROOT / "LICENSE", OUT / "LICENSE")

(OUT / "requirements.txt").write_text("""--extra-index-url https://download.pytorch.org/whl/cpu
torch==2.11.0
imdlbenco==0.1.29
albumentations==1.3.0
timm==1.0.32
einops
pandas
opencv-python-headless
""")
(OUT / ".gitattributes").write_text("*.pt filter=lfs diff=lfs merge=lfs -text\n*.jpg filter=lfs diff=lfs merge=lfs -text\n"
                                    "*.png filter=lfs diff=lfs merge=lfs -text\n")
(OUT / "README.md").write_text("""---
title: MAMQ-Net robustness demo
emoji: 🔍
colorFrom: gray
colorTo: pink
sdk: gradio
sdk_version: 6.34.0
python_version: "3.11"
app_file: app.py
license: other
---

# MAMQ-Net under real-world degradations (research demo)

Image-forgery localisation with MAMQ-Net (NeurIPS 2026), retrained by us on CASIAv2 with the
authors' recipe (A), next to our robustness variants (B: degradation training; C: paired view +
query consistency; C0: its control; D: B + JPEG quantisation-table FiLM). Upload an image, apply a
post-processing attack and compare two models side by side; add the true mask to score them.
The benchmark table shows full-protocol F1 (authors' IMDLBenCo attacks and evaluators).

**Research use only.** Models are trained on CASIAv2 (research licence) for 15 epochs with one
seed, and contain weights derived from MiT-B3 (ImageNet) and NoisePrint++ (TruFor). Code: MIT
(ours and upstream jmhppj/MAMQ-Net). Example images are from the CASIAv1 test set.
""", encoding="utf-8")
size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 2**20
print(f"built {OUT} ({size:.0f} MB): " + ", ".join(sorted(p.name for p in (OUT / 'weights').glob('*.pt'))))
