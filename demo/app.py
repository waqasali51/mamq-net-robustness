"""MAMQ-Net robustness demo: the paper's model (as we trained it) next to our variants, side by side.

Run locally (repo root):  python demo/app.py            -> http://127.0.0.1:7860
Weights:                  python scripts/export_demo_weights.py A_baseline B_strongaug ...
Device:                   DEMO_DEVICE=cuda python demo/app.py   (default cpu)

Upload an image (JPEG keeps its quantisation tables, which variant D reads), optionally a
ground-truth mask, pick a post-processing attack, and compare two models. Benchmark scores are
the full-protocol numbers from results/summary.csv (CASIAv2-trained, 15 epochs, single seed).
Research use only: the models are trained on CASIAv2 and contain ImageNet MiT-B3 and
NoisePrint++ derived weights (see README, Licenses).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / "mamqx").is_dir() else HERE  # repo layout or flat Space layout
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from mamqx import degrade  # noqa: E402
from mamqx.infer import load_model, predict  # noqa: E402

DEVICE = os.environ.get("DEMO_DEVICE", "cpu")
torch.set_num_threads(max(1, os.cpu_count() or 1))
WEIGHTS = ROOT / "demo" / "weights" if (ROOT / "demo" / "weights").is_dir() else ROOT / "weights"
SCORES = next(p for p in (ROOT / "results" / "summary.csv", ROOT / "summary.csv") if p.exists())
EXAMPLES = HERE / "examples"
# one attack per example so the set shows both outcomes: B recovers 0610/0880 under the social chains
# where A fails; at JPEG 70 B partly recovers 0455 (F1 0.58 vs 0.00); 0012 is clean (results/per_image)
EXAMPLE_ATTACK = {"0012": "None", "0455": "JPEG quality 70", "0610": "Social media heavy: ×0.5 + JPEG 50",
                  "0880": "Social media: ×0.75 + JPEG 70"}

LABELS = {
    "A_baseline": "A · MAMQ-Net as published (our training)",
    "B_strongaug": "B · + strong degradation training",
    "C_consistency": "C · B + paired heavy view + query consistency",
    "C0_pairedctrl": "C0 · B + paired heavy view (no consistency)",
    "D_dqtfilm": "D · B + JPEG-table (DQT) FiLM",
}
ORDER = list(LABELS)
AVAILABLE = [r for r in ORDER if (WEIGHTS / f"{r}.pt").exists()]
_MODELS: dict[str, torch.nn.Module] = {}

ATTACKS = {
    "None": "clean",
    "JPEG quality 90": "jpeg90", "JPEG quality 70": "jpeg70", "JPEG quality 50": "jpeg50",
    "Gaussian blur 7×7": "blur7", "Gaussian blur 15×15": "blur15",
    "Gaussian noise (variance 11)": "noise11", "Gaussian noise (variance 23)": "noise23",
    "Social media: ×0.75 + JPEG 70": "social", "Social media heavy: ×0.5 + JPEG 50": "social_heavy",
}
DATASETS = {"casia1": "CASIAv1", "columbia": "Columbia", "coverage": "COVERAGE"}


def model(run):
    if run not in _MODELS:
        _MODELS[run] = load_model(WEIGHTS / f"{run}.pt", DEVICE)[0]
    return _MODELS[run]


def overlay(rgb, prob):
    """Image dimmed to 60%; predicted tampered region (p > 0.5) tinted magenta, stronger where p is higher."""
    tint = np.array([238, 60, 150], np.float32)
    a = (0.35 + 0.5 * np.clip(prob, 0, 1))[..., None] * (prob[..., None] > 0.5)
    return (rgb.astype(np.float32) * 0.6 * (1 - a) + tint * a).clip(0, 255).astype(np.uint8)


def f1_iou(prob, gt):
    p, g = prob > 0.5, gt
    tp, fp, fn = (p & g).sum(), (p & ~g).sum(), (~p & g).sum()
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    iou = tp / max(tp + fp + fn, 1)
    return f1, iou


def scores_table(runs):
    df = pd.read_csv(SCORES)
    df = df[df.run.isin(runs)]
    fam = df.condition.map(degrade.FAMILY)
    rows = []
    for run in runs:
        for ds, name in DATASETS.items():
            d = df[(df.run == run) & (df.dataset == ds)]
            if d.empty:
                continue
            f = fam[d.index]
            row = {"Model": run.split("_")[0], "Dataset": name,
                   "Clean F1": d[d.condition == "clean"].f1.mean()}
            for k, lab in (("jpeg", "JPEG avg"), ("blur", "Blur avg"), ("noise", "Noise avg")):
                row[lab] = d[f == k].f1.mean()
            row["Social heavy"] = d[d.condition == "social_heavy"].f1.mean()
            rows.append(row)
    if not rows:
        return pd.DataFrame({"Model": [], "Dataset": []})
    return pd.DataFrame(rows).round(3)


def run(image_path, mask, attack, left, right):
    if image_path is None:
        raise gr.Error("Upload an image or pick an example.")
    im = Image.open(image_path)
    qt = {k: list(v) for k, v in im.quantization.items()} if im.format == "JPEG" else None
    rgb = np.asarray(im.convert("RGB"))
    d = degrade.apply_condition(rgb, ATTACKS[attack], seed=0)
    img, qt = d.image, d.qtables or qt
    gt = None
    if mask is not None:
        g = np.asarray(Image.fromarray(np.asarray(mask)).convert("L").resize(img.shape[1::-1], Image.NEAREST))
        gt = g > 127
    outs, notes = [], []
    for r in (left, right):
        rid = {v: k for k, v in LABELS.items()}[r]
        prob = predict(model(rid), img, qt)
        outs.append(overlay(img, prob))
        frac = (prob > 0.5).mean()
        if gt is not None:
            f1, iou = f1_iou(prob, gt)
            notes.append(f"**{rid.split('_')[0]}**: F1 {f1:.3f}, IoU {iou:.3f}, area flagged {frac:.1%}")
        else:
            notes.append(f"**{rid.split('_')[0]}**: area flagged {frac:.1%} (add the true mask to score it)")
    qt_note = "JPEG tables present (used by D)." if qt else "No JPEG tables (D receives a zero descriptor)."
    return img, outs[0], outs[1], "  \n".join(notes + [qt_note])


def build():
    choices = [LABELS[r] for r in AVAILABLE]
    right_default = choices[-1] if len(choices) > 1 else choices[0]
    examples = []
    for p in sorted(EXAMPLES.glob("*_image.*")):
        m = next(EXAMPLES.glob(p.name.replace("_image", "_mask").rsplit(".", 1)[0] + ".*"), None)
        attack = next((a for k, a in EXAMPLE_ATTACK.items() if k in p.name), "None")
        examples.append([str(p), str(m) if m else None, attack, choices[0], right_default])
    with gr.Blocks(title="MAMQ-Net robustness demo") as app:
        gr.Markdown(
            "## MAMQ-Net under real-world degradations\n"
            "Image-forgery localisation with the NeurIPS 2026 MAMQ-Net (A, trained by us on CASIAv2 "
            "with the authors' recipe) next to our robustness variants. Magenta = predicted tampered region. "
            "Research demo; models trained on CASIAv2 for 15 epochs, single seed.")
        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(type="filepath", label="Image (JPEG keeps its quantisation tables)")
                mask = gr.Image(type="numpy", label="Ground-truth mask (optional, white = tampered)")
                attack = gr.Dropdown(list(ATTACKS), value="None", label="Post-processing attack")
                left = gr.Dropdown(choices, value=choices[0], label="Left model")
                right = gr.Dropdown(choices, value=right_default, label="Right model")
                go = gr.Button("Localise", variant="primary")
            with gr.Column(scale=2):
                with gr.Row():
                    shown = gr.Image(label="Input after attack", interactive=False)
                with gr.Row():
                    out_l = gr.Image(label="Left model", interactive=False, height=340)
                    out_r = gr.Image(label="Right model", interactive=False, height=340)
                notes = gr.Markdown()
        if examples:
            gr.Examples(examples, [image, mask, attack, left, right], label="CASIAv1 test images (research use)")
        gr.Markdown("### Benchmark F1 (full paper protocol, mean over test images)")
        table = gr.Dataframe(scores_table(AVAILABLE), interactive=False)
        go.click(run, [image, mask, attack, left, right], [shown, out_l, out_r, notes])
        for dd in (left, right):
            dd.change(lambda a, b: scores_table([{v: k for k, v in LABELS.items()}[x] for x in dict.fromkeys([a, b])]),
                      [left, right], table)
    return app


if __name__ == "__main__":
    build().launch(server_name=os.environ.get("DEMO_HOST", "127.0.0.1"), server_port=int(os.environ.get("PORT", 7860)))
