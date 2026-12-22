"""README banner: one CASIAv1 test image, clean and after a heavy social-media chain, with every variant's prediction,
next to F1 under that chain on the whole CASIAv1 test set.

Usage (repo root, after scripts/make_gallery.py): python scripts/make_hero.py  -> figures/hero.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path.cwd()
GAL = ROOT / "report" / "gallery"
KEY = "casia1_0628"
RUNS = ["A_baseline", "B_strongaug", "C0_pairedctrl", "C_consistency", "D_dqtfilm"]
SHORT = ["A", "B", "C0", "C", "D"]
NAME = ["paper's recipe", "+ degradation aug.", "+ heavy view", "+ consistency loss ★", "+ DQT-FiLM (on B) ★"]
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, MUTE = "#1b1b1b", "#666666"
plt.rcParams["font.family"] = "DejaVu Sans"

g = json.loads((GAL / "gallery.json").read_text())
assert g["runs"] == RUNS, g["runs"]
f1 = {it["key"]: it["f1"] for it in g["items"]}
s = pd.read_csv(ROOT / "results" / "summary.csv")
heavy = s[(s.dataset == "casia1") & (s.condition == "social_heavy")].set_index("run")["f1"]

fig = plt.figure(figsize=(12, 4.0), dpi=200)
fig.patch.set_facecolor("white")
gs = fig.add_gridspec(2, 2, width_ratios=[2.45, 1], wspace=0.08, hspace=0.32, left=0.075, right=0.985,
                      top=0.80, bottom=0.08)
heads = ["Input", "Truth"] + SHORT
for row, (cond, label) in enumerate([("clean", "Clean"), ("social_heavy", "×0.5 + JPEG 50")]):
    ax = fig.add_subplot(gs[row, 0])
    ax.imshow(Image.open(GAL / f"{KEY}_{cond}.jpg"))
    ax.set_axis_off()
    ax.text(-0.012, 0.5, label, transform=ax.transAxes, ha="right", va="center", fontsize=9.5, fontweight="bold",
            color=INK, rotation=90)
    for i, h in enumerate(heads):
        x = (i + 0.5) / 7
        if row == 0:
            ax.text(x, 1.04, h, transform=ax.transAxes, ha="center", va="bottom", fontsize=10, fontweight="bold",
                    color=INK if i < 2 else COL[i - 2])
        if i >= 2:
            v = f1[f"{KEY}_{cond}"][RUNS[i - 2]]
            ax.text(x, -0.035, f"F1 {v:.2f}", transform=ax.transAxes, ha="center", va="top", fontsize=8.5,
                    color=INK if v >= 0.5 else "#c0392b", fontweight="bold" if v < 0.5 else "normal")

ax = fig.add_subplot(gs[:, 1])
ys = list(range(len(RUNS)))[::-1]
vals = [heavy[r] for r in RUNS]
ax.barh(ys, vals, color=COL, height=0.62)
for y, v, n, k in zip(ys, vals, NAME, SHORT):
    ax.text(v + 0.008, y, f"{v:.3f}", va="center", fontsize=9.5, fontweight="bold", color=INK)
    ax.text(-0.012, y, f"{k}  {n}", va="center", ha="right", fontsize=8.6, color=INK)
ax.set_xlim(0, 0.6)
ax.set_ylim(-0.6, len(RUNS) - 0.4)
ax.set_yticks([])
ax.set_xticks([0, 0.2, 0.4])
ax.tick_params(axis="x", labelsize=8, colors=MUTE, length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.grid(axis="x", color="#e6e6e6", lw=0.8)
ax.set_axisbelow(True)
ax.set_title("Pixel F1 on all 920 CASIAv1 test images\nafter ×0.5 + JPEG 50", fontsize=9.5, color=INK,
             loc="right", pad=6)
# the bar labels sit left of the axis; push the axis right to make room
pos = ax.get_position()
ax.set_position([pos.x0 + 0.095, pos.y0, pos.width - 0.095, pos.height])
fig.text(0.075, 0.95, "One CASIAv1 test photo, clean and after a heavy social-media chain (downscale ×0.5, JPEG 50, "
         "restore size)", fontsize=11.5, fontweight="bold", color=INK)
fig.text(0.075, 0.895, "Magenta: predicted edit. Right: the same chain over the whole test set, where B, C0, C and D all "
         "beat the paper's recipe. ★ our proposed modifications.", fontsize=9, color=MUTE)
fig.savefig(ROOT / "figures" / "hero.png", facecolor="white")
print("wrote figures/hero.png")
