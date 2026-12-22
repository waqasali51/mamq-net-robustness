"""Method schematic: MAMQ-Net data flow and where variants B, C0, C and D change it.

Usage (repo root): python scripts/make_schematic.py  -> figures/fig0_method.png/.svg
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

FIG = Path.cwd() / "figures"
INK, INK2, EDGE, FILL = "#191919", "#666666", "#9c9c9c", "#f4f4f4"
C_B, C_C0, C_C, C_D = "#f47230", "#00b894", "#f2a600", "#ee7fac"  # same slots as the result figures

fig, ax = plt.subplots(figsize=(12.5, 5.2))
ax.set_xlim(0, 125); ax.set_ylim(0, 52); ax.axis("off")


def box(x, y, w, h, text, fc=FILL, ec=EDGE, lw=1.0, fs=8.6, bold=False, color=INK, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(x0, y0, x1, y1, color=EDGE, ls="-", lw=1.3):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, color=color, lw=lw, ls=ls,
                                 shrinkA=0, shrinkB=0))


# ---- upstream MAMQ-Net (grey)
box(1, 30, 13, 9, "Input image\n512×512")
box(19, 38, 20, 8, "RGB encoder\nMiT-B3 (4 stages)")
box(19, 22, 20, 11, "MNFM noise view\nSRM (fixed) + Bayar\n+ Noiseprint++ → 3×3 conv")
box(44, 22, 20, 11, "Noise encoder\nMiT-B3 (4 stages)")
box(69, 30, 17, 11, "DFCM per stage\n(RGB ↔ noise\ncross-guidance)")
box(91, 30, 15, 11, "MFAM per stage\nqueries Q1…Q4\n(16 × C_i)")
box(110, 30, 14, 11, "QMFD decoder\n+ ESM edges\n→ mask")
arrow(14, 34.5, 19, 42); arrow(14, 34.5, 19, 27.5); arrow(39, 27.5, 44, 27.5)
arrow(39, 42, 69, 38); arrow(64, 27.5, 69, 33); arrow(86, 35.5, 91, 35.5); arrow(106, 35.5, 110, 35.5)
ax.text(1, 49, "A: MAMQ-Net (upstream, unchanged)", fontsize=10.5, fontweight="bold", color=INK)
ax.text(40, 49, "loss = 0.2·Dice(mask) + 0.8·Dice(edge)", fontsize=8.4, color=INK2, va="baseline")

# ---- B: training degradations
box(1, 4, 20, 13, "B = A + degradation training\nrescale ×U(0.5, 1), p 0.4\nJPEG QF 50–100, p 0.6", fc="#fde3d6", ec=C_B, lw=1.4)
arrow(10, 17, 7.5, 30, color=C_B, lw=1.6)
# ---- D: DQT FiLM (placed under the noise branch it modulates)
box(25, 4, 31, 13, "D = B + DQT-FiLM\nJPEG quantisation tables (2×64 + flag)\n→ MLP → FiLM (γ, β) on the noise view\n"
    "and on the noise features of stages 1–4", fc="#fce5ee", ec=C_D, lw=1.4)
arrow(33, 17, 29, 22, color=C_D, lw=1.6, ls="--"); arrow(52, 17, 74, 30, color=C_D, lw=1.6, ls="--")
# ---- C0: paired heavy view (control)
box(60, 4, 27, 13, "C0 = B + paired heavy view\nsecond copy ×0.5–0.8 → JPEG QF 45–60\nsame network, both views\n"
    "supervised (control for C)", fc="#d4f3ea", ec=C_C0, lw=1.4)
# ---- C: consistency loss (placed under the queries it regularises)
box(91, 4, 33, 13, "C = C0 + query consistency loss\nL_cons = 1 − cos(Q_i heavy, stop-grad Q_i clean)\n"
    "on batch-centred queries, mean over Q1–Q4\nweight 0.5", fc="#fdefcc", ec=C_C, lw=1.4)
arrow(100, 17, 98.5, 30, color=C_C, lw=1.6, ls="--")
ax.text(124, 49, "lineage:  A → B → C0 → C,   B → D", fontsize=8.4, color=INK2, va="baseline", ha="right")
fig.tight_layout()
for ext in ("png", "svg"):
    fig.savefig(FIG / f"fig0_method.{ext}", dpi=220, bbox_inches="tight", facecolor="white")
print("wrote figures/fig0_method.png")
