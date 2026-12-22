"""End-to-end methodology figure: training data and variants (a), the MAMQ-Net model with our two
modifications (b), and the evaluation protocol with the planned comparisons (c).

Usage (repo root): python scripts/make_pipeline.py  -> figures/fig0_pipeline.png/.svg
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

FIG = Path.cwd() / "figures"
INK, INK2, EDGE = "#1b1b1b", "#5c5c5c", "#8f8f8f"
GREY, PANEL = "#f2f2f2", "#fafafa"
C = {"A": "#257de0", "B": "#f47230", "C0": "#00b894", "C": "#f2a600", "D": "#ee7fac"}
LIGHT = {"B": "#fde3d6", "C0": "#d4f3ea", "C": "#fdefcc", "D": "#fce5ee", "A": "#dbe9fb"}
RGB_F, RGB_E = "#e3eefb", "#5b8fd1"      # RGB branch
NOI_F, NOI_E = "#eceaf6", "#7c6fb0"      # noise branch
CLS_F = "#fff4e0"                          # classical filters

W, H = 190.0, 175.0
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
plt.rcParams["font.family"] = "DejaVu Sans"


def box(x, y, w, h, text="", fc=GREY, ec=EDGE, lw=0.7, fs=6.2, bold=False, color=INK, ls="-", r=1.2,
        ha="center", va="center", tx=None, ty=None, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                ls=ls, zorder=z))
    if text:
        ax.text(x + w / 2 if tx is None else tx, y + h / 2 if ty is None else ty, text, ha=ha, va=va, fontsize=fs,
                color=color, fontweight="bold" if bold else "normal", linespacing=1.25, zorder=z + 1)


def arrow(x0, y0, x1, y1, color=EDGE, lw=0.8, ls="-", ms=6, z=3, style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 ls=ls, shrinkA=0, shrinkB=0, zorder=z, connectionstyle=f"arc3,rad={rad}"))


def text(x, y, s, fs=6.2, color=INK, bold=False, ha="left", va="center", italic=False, z=4):
    ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va=va, fontweight="bold" if bold else "normal",
            style="italic" if italic else "normal", zorder=z, linespacing=1.25)


def panel(y0, y1, letter, title):
    ax.add_patch(Rectangle((0.5, y0), W - 1, y1 - y0, fc=PANEL, ec="#d6d6d6", lw=0.6, zorder=0))
    text(3, y1 - 3.6, letter, fs=8.5, bold=True)
    text(8, y1 - 3.6, title, fs=7.4, bold=True)


def chip(x, y, key, w=6.2, h=3.6, fs=5.6):
    box(x, y, w, h, key, fc=C[key], ec=C[key], fs=fs, bold=True, color="white", r=0.8, z=5)


# =============================================================== (a) training data and variants
panel(135, 174, "a", "Training data and the five variants (one change at a time)")
box(3, 140, 30, 25, "CASIAv2 training set\n5,123 tampered images\nwith pixel masks\n\n15 epochs, batch 32,\nAdamW, cosine LR\n1e-4 → 5e-7, seed 42",
    fc="white", fs=5.9)
arrow(33, 152.5, 38, 152.5)
box(38, 140, 50, 25, "", fc="white")
text(40, 162, "Augmentation (view 1)", fs=6.2, bold=True)
chip(40, 154.3, "A")
text(47.5, 156.1, "IMDL-BenCo default:\nJPEG QF 70–100, p 0.2", fs=5.6)
for i, k in enumerate(["B", "C0", "C", "D"]):
    chip(40 + i * 6.8, 146.6, k, w=6.0)
text(40, 143, "rescale ×0.5–1 (p 0.4), JPEG QF 50–100 (p 0.6)", fs=5.5)
arrow(88, 152.5, 93, 152.5)
box(93, 140, 42, 25, "", fc=LIGHT["C0"], ec=C["C0"], lw=0.9)
text(95, 162, "Heavy second view (view 2)", fs=6.2, bold=True)
chip(95, 154.3, "C0")
chip(101.8, 154.3, "C")
text(109.2, 156.1, "only", fs=5.6, color=INK2)
text(95, 148.6, "same image: downscale ×0.5–0.8,\nJPEG QF 45–60, restore size;\nboth views supervised", fs=5.6)
arrow(135, 152.5, 140, 152.5)
box(140, 140, 47, 25, "", fc="white")
text(142, 162, "Variants and what each isolates", fs=6.2, bold=True)
rows = [("A", "paper's recipe", "reference"), ("B", "A + degradation aug.", "B − A"),
        ("C0", "B + heavy view", "C0 − B"), ("C", "C0 + consistency loss", "C − C0 ★"),
        ("D", "B + DQT-FiLM", "D − B ★")]
for i, (k, what, iso) in enumerate(rows):
    yy = 157.2 - i * 3.9
    chip(142, yy - 1.5, k, w=5.4, h=3.0, fs=5.2)
    text(148.6, yy, what, fs=5.4)
    text(185.5, yy, iso, fs=5.4, ha="right", color=INK2, bold=iso.endswith("★"))
text(186.5, 137.2, "★ = our two proposed modifications", fs=5.2, ha="right", color=INK2, italic=True)

# =============================================================== (b) the model
panel(55, 132, "b", "MAMQ-Net (authors' code, unchanged) and where our two modifications attach")
# input
box(3, 100, 15, 14, "Input image\n512 × 512\n(view 1 or 2)", fc="white", fs=5.6)
# MNFM classical filters
box(21, 72, 36, 24, "", fc=CLS_F, ec="#d49a2a", lw=0.9)
text(39, 93.2, "MNFM: classical forensic filters", fs=5.2, bold=True, ha="center")
box(24, 84, 9.2, 6, "SRM\nhigh-pass", fc="white", fs=5.0)
box(34.4, 84, 9.2, 6, "Bayar\nconv", fc="white", fs=5.0)
box(44.8, 84, 9.2, 6, "Noise-\nPrint++", fc="white", fs=5.0)
for xx in (28.6, 39.0, 49.4):
    arrow(xx, 84, 38.5, 80.6, lw=0.6, ms=4)
box(26.5, 75.8, 24, 4.8, "3×3 conv → noise image", fc="white", fs=5.0)
text(38.5, 73.8, "fixed · constrained · frozen", fs=5.0, ha="center", color=INK2, italic=True)
arrow(18, 108, 60, 106.5, color=RGB_E)            # image -> RGB encoder
arrow(10.5, 100, 22, 90, color=NOI_E, rad=0.15)   # image -> filters
arrow(50.5, 78.2, 60, 73.5, color=NOI_E)          # noise image -> noise encoder

# encoder stages and DFCM
xs = [60 + i * 20 for i in range(4)]
for i, x in enumerate(xs):
    box(x, 102.5, 15, 8, f"RGB stage {i + 1}\nMiT-B3", fc=RGB_F, ec=RGB_E, fs=5.3)
    box(x, 68.8, 15, 8, f"noise stage {i + 1}\nMiT-B3", fc=NOI_F, ec=NOI_E, fs=5.3)
    box(x + 1.5, 84.5, 12, 9, "DFCM\ncross-\nguidance", fc="white", ec=INK2, fs=5.0)
    arrow(x + 4.5, 102.5, x + 4.5, 93.5, color=RGB_E, lw=0.7, ms=4.5)
    arrow(x + 10.5, 93.5, x + 10.5, 102.5, color=RGB_E, lw=0.7, ms=4.5)
    arrow(x + 4.5, 76.8, x + 4.5, 84.5, color=NOI_E, lw=0.7, ms=4.5)
    arrow(x + 10.5, 84.5, x + 10.5, 76.8, color=NOI_E, lw=0.7, ms=4.5)
    if i < 3:
        arrow(x + 15, 106.5, x + 20, 106.5, color=RGB_E, lw=0.7, ms=4.5)
        arrow(x + 15, 72.8, x + 20, 72.8, color=NOI_E, lw=0.7, ms=4.5)
    # MFAM per stage
    box(x, 113.5, 15, 6.2, f"MFAM → Q{i + 1}", fc="white", ec=INK2, fs=5.3)
    arrow(x + 7.5, 110.5, x + 7.5, 113.5, color=INK2, lw=0.6, ms=4)
    if i < 3:
        arrow(x + 15, 116.6, x + 20, 116.6, color=INK2, lw=0.6, ms=4)
text(58.5, 116.6, "learnable\nqueries", fs=4.9, color=INK2, ha="right")
text(59, 97.0, "Rᵢ", fs=5.6, color=RGB_E, ha="right")
text(59, 82.5, "Nᵢ", fs=5.6, color=NOI_E, ha="right")

# decoder and edge head
box(142, 84, 16, 32, "QMFD\ndecoder\n\nfuse Rᵢ, Nᵢ\n(dilated conv)\n× queries Qᵢ\n→ upsample,\nconcatenate", fc="white", ec=INK, fs=5.1)
arrow(135, 116.6, 142, 110, color=INK2, lw=0.6, ms=4)
arrow(135, 106.5, 142, 100, color=RGB_E, lw=0.6, ms=4)
arrow(135, 72.8, 142, 90, color=NOI_E, lw=0.6, ms=4)
box(162, 94, 24, 12, "tamper mask M\n(probability,\nthreshold 0.5)", fc="white", ec=INK, fs=5.3)
arrow(158, 100, 162, 100, color=INK)
box(142, 69.5, 16, 9.5, "ESM\nedge head", fc="white", ec=INK2, fs=5.2)
arrow(135, 104.5, 141.8, 77, color=RGB_E, lw=0.6, ms=4, rad=-0.15)
box(162, 70, 24, 9, "edge map E", fc="white", ec=INK2, fs=5.3)
arrow(158, 74.3, 162, 74.3, color=INK2)
# loss
box(140, 58, 47, 9, "", fc="white", ec=INK)
text(142, 64.3, "Loss  L = 0.2·Dice(M) + 0.8·Dice(E)", fs=5.4, bold=True)
text(142, 60.4, "C0, C: both views summed;  C: + 0.5 · L_cons", fs=5.0, color=INK2)

# modification 1: DQT-FiLM
box(3, 58, 33, 11.5, "", fc=LIGHT["D"], ec=C["D"], lw=1.0)
chip(5, 64.8, "D", w=5.2, h=3.4, fs=5.2)
text(11.5, 66.5, "DQT-FiLM (ours)", fs=5.7, bold=True)
text(5, 61.3, "JPEG tables (2×64 + flag) → MLP\n→ γ, β (zero-initialised)", fs=5.0)
ax.plot([36, 56], [61.5, 61.5], color=C["D"], lw=0.9, ls=(0, (3, 1.6)), zorder=3)
ax.plot([56, 136], [61.5, 61.5], color=C["D"], lw=0.9, ls=(0, (3, 1.6)), zorder=3)
arrow(51, 61.5, 51, 72, color=C["D"], lw=0.9, ms=5)
for x in xs:
    arrow(x + 7.5, 61.5, x + 7.5, 68.8, color=C["D"], lw=0.9, ms=5)
text(96, 58.6, "N ← N ⊙ (1 + γ) + β   at the MNFM output and after each noise stage", fs=5.0, color="#b83f78",
     ha="center")

# modification 2: consistency loss on the queries
box(160, 108.5, 27, 15, "", fc=LIGHT["C"], ec=C["C"], lw=1.0)
chip(162, 118.0, "C", w=5.2, h=3.4, fs=5.2)
text(168.5, 119.7, "consistency\nloss (ours)", fs=5.2, bold=True, va="center")
text(162, 112.4, "1 − cos(Q̃ᵢ heavy, sg Q̃ᵢ clean)\nQ̃ batch-centred, i = 1…4", fs=4.4)
arrow(140, 123.0, 160, 117.0, color=C["C"], lw=0.9, ms=5, ls=(0, (3, 1.6)))
for x in xs:
    ax.plot([x + 7.5, x + 7.5], [119.7, 123.0], color=C["C"], lw=0.9, zorder=3)
ax.plot([xs[0] + 7.5, 140], [123.0, 123.0], color=C["C"], lw=0.9, ls=(0, (3, 1.6)), zorder=3)
text(97.5, 125.0, "Q₁…Q₄ of view 1 and view 2", fs=4.9, color="#b07a00", ha="center")

# =============================================================== (c) evaluation
panel(1, 53, "c", "Evaluation protocol (authors' IMDL-BenCo code, parity-tested) and the planned comparisons")
box(3, 6, 27, 38, "", fc="white")
text(5, 40.5, "Test sets", fs=6.0, bold=True)
text(5, 26, "CASIAv1\n920 images\n\nColumbia\n180 images\n\nCOVERAGE\n100 images", fs=5.6)
arrow(30, 25, 35, 25)
box(35, 6, 46, 38, "", fc="white")
text(37, 40.5, "25 conditions per test set", fs=6.0, bold=True)
conds = [("clean", "1"), ("JPEG quality 100, 90 … 50", "6"), ("Gaussian blur, kernel 3–23", "6"),
         ("Gaussian noise, variance 3–23", "6"), ("rescale ×0.5, 0.75, 1.25, 1.5", "4"),
         ("social chains (ours): ×0.75 + QF70,\n×0.5 + QF50", "2")]
yy = 35.0
for name, n in conds:
    text(37, yy, name, fs=5.4)
    text(79, yy, n, fs=5.4, ha="right", bold=True)
    yy -= 4.6 if "\n" not in name else 5.4
text(37, 8.6, "first four groups: the paper's own test grid", fs=4.9, color=INK2, italic=True)
arrow(81, 25, 86, 25)
box(86, 6, 37, 38, "", fc="white")
text(88, 40.5, "Per image, every variant", fs=6.0, bold=True)
text(88, 31.5, "pixel F1 and IoU at 0.5,\npixel AUC (IMDL-BenCo\nevaluators, fp32)", fs=5.4)
text(88, 20.5, "final-epoch model only;\nno test image used for\nmodel selection", fs=5.4)
text(88, 10.5, "5 variants × 3 sets\n× 25 conditions", fs=5.4, color=INK2)
arrow(123, 25, 128, 25)
box(128, 20.5, 58, 23.5, "", fc="white", ec=INK, lw=0.9)
text(130, 40.6, "Within the study (the claims)", fs=6.0, bold=True)
text(130, 35.6, "paired per-image difference, 95% bootstrap CI", fs=5.2, color=INK2)
for i, (lab, what, k) in enumerate([("B − A", "degradation aug.", "B"), ("C0 − B", "heavy view", "C0"),
                                    ("C − C0", "consistency loss ★", "C"), ("D − B", "DQT-FiLM ★", "D")]):
    xx = 130
    yy = 32.4 - i * 3.0
    ax.add_patch(Rectangle((xx, yy - 1.1), 2.2, 2.2, fc=C[k], ec="none", zorder=5))
    text(xx + 3.2, yy, f"{lab}  {what}", fs=5.2, bold=lab in ("C − C0", "D − B"))
box(128, 6, 58, 12.5, "", fc="white")
text(130, 15.6, "Against published results (context)", fs=6.0, bold=True)
text(130, 10.4, "same-data models: IMDL-BenCo Protocol-MVSS\n(TruFor, IML-ViT, CAT-Net, MVSS-Net)\n"
     "paper (826k images): retention = attacked F1 ÷ clean F1", fs=5.2)

for ext in ("png", "svg"):
    fig.savefig(FIG / f"fig0_pipeline.{ext}", dpi=300, facecolor="white")
print("wrote figures/fig0_pipeline.png")
