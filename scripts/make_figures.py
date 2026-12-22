"""Make every figure and table of the report from results/ and runs/.

Usage (repo root): python scripts/make_figures.py [--only conditions curves robustness retention delta
                                                    qualitative tables]
Outputs: figures/*.png (+ .svg) and results/tables/*.md (+ .csv).

Comparison design (see README, "Comparing with the paper"):
  * A-D are compared with each other: same data, schedule, seed and evaluation code.
  * Against the paper, every test condition, metric and averaging rule is the paper's own (IMDLBenCo
    wrappers and evaluators, checked identical in tests/test_protocol.py); only the training scale
    differs. Tables therefore put the paper's numbers in the paper's table formats next to ours, add
    published CASIAv2-only models (IMDL-BenCo Protocol-MVSS) as a same-training-data reference, and
    report retention = attacked F1 / clean F1, a scale-free robustness measure comparable with the paper.

Style: light surface; variants take the validated reference slots in display order (blue, orange, aqua, yellow, magenta); the
paper is a neutral grey reference mark; 2 px lines, legend plus direct labels, recessive grid.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from mamqx import degrade  # noqa: E402

FIG, TAB, RES = ROOT / "figures", ROOT / "results" / "tables", ROOT / "results"
FIG.mkdir(exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)

RUNS = {  # id -> (label, colour)
    "A_baseline": ("A  Baseline (faithful)", "#257de0"),
    "B_strongaug": ("B  + degradation training", "#f47230"),
    "C0_pairedctrl": ("C0 + paired views, no consistency (control)", "#00b894"),
    "C_consistency": ("C  + query consistency", "#f2a600"),
    "D_dqtfilm": ("D  + DQT-FiLM", "#ee7fac"),
}
SHORT = {k: k.split("_")[0] for k in RUNS}
PAPER_C = "#7a7a7a"
DS_LABEL = {"casia1": "CASIAv1", "columbia": "Columbia", "coverage": "COVERAGE"}
FAM_LABEL = {"jpeg": "JPEG (QF 100–50)", "blur": "Gaussian blur (k 3–23)", "noise": "Gaussian noise (var 3–23)",
             "scale": "Rescale (×0.5–1.5)", "social": "Social-media chains (ours)"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.labelcolor": TEXT2, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "text.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.dpi": 110, "savefig.dpi": 220, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print("wrote figures/" + name + ".png")


def write_table(name, md, df=None):
    (TAB / f"{name}.md").write_text(md.strip() + "\n", encoding="utf-8")
    if df is not None:
        df.to_csv(TAB / f"{name}.csv", index=False)
    print("wrote results/tables/" + name + ".md")


def f3(v):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


def bold_best(vals):
    best = np.nanmax([v for v in vals if v is not None] or [np.nan])
    return [f"**{f3(v)}**" if v is not None and not np.isnan(v) and v == best else f3(v) for v in vals]


# ------------------------------------------------------------------ data
def load_results():
    p = RES / "per_image"
    files = sorted(p.glob("*.csv")) if p.exists() else []
    if not files:
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df[df.condition.isin(degrade.CONDITIONS)]
    df["family"] = df.condition.map(degrade.FAMILY)
    return df


def paper_ref():
    return pd.read_csv(RES / "paper_reference.csv")


def mvss_ref():
    return pd.read_csv(RES / "reference_protocol_mvss.csv", comment="#")


def present(df):
    return [r for r in RUNS if r in set(df.run)]


def dsets(df):
    return [d for d in DS_LABEL if d in set(df.dataset)]


def cond_mean(df, run, ds, cond, metric="f1"):
    s = df[(df.run == run) & (df.dataset == ds) & (df.condition == cond)][metric]
    return float(s.mean()) if len(s) else np.nan


def family_mean(df, run, ds, fam, metric="f1"):
    """Paper rule (Tables 11/12): mean over the attack levels of one family (clean excluded)."""
    s = df[(df.run == run) & (df.dataset == ds) & (df.family == fam)]
    return float(s.groupby("condition")[metric].mean().mean()) if len(s) else np.nan


def pref(ds, cond, metric="f1"):
    p = paper_ref()
    s = p[(p.dataset == ds) & (p.condition == cond) & (p.metric == metric)]["value"]
    return float(s.iloc[0]) if len(s) else np.nan


# ------------------------------------------------------------------ figure 1: the degradations
def fig_conditions():
    from PIL import Image
    items = json.loads((ROOT / "data_lists" / "casia1.json").read_text())
    img_p, m_p = items[455]
    img = np.asarray(Image.open(ROOT / "data" / "extract" / img_p).convert("RGB"))
    m = np.asarray(Image.open(ROOT / "data" / "extract" / m_p).convert("L")) > 127
    conds = ["clean", "jpeg50", "blur11", "noise23", "social", "social_heavy"]
    fig, axes = plt.subplots(2, len(conds) + 1, figsize=(2.05 * (len(conds) + 1), 4.4))
    ys, xs = np.where(m)
    h = 48
    y0 = int(np.clip(ys.mean() - h, 0, img.shape[0] - 2 * h)); x0 = int(np.clip(xs.mean() - h, 0, img.shape[1] - 2 * h))
    for ax in axes.ravel():
        ax.axis("off")
    axes[0, 0].imshow(m, cmap="gray"); axes[0, 0].set_title("Ground truth", fontsize=9)
    axes[1, 0].text(0.5, 0.5, "enlarged crop\n(tampered\nregion)", ha="center", va="center", color=TEXT2,
                    transform=axes[1, 0].transAxes)
    for j, c in enumerate(conds, 1):
        d = degrade.apply_condition(img, c, seed=1).image
        axes[0, j].imshow(d); axes[0, j].set_title(degrade.CONDITION_LABELS[c].replace(" (", "\n("), fontsize=8.5)
        axes[0, j].add_patch(plt.Rectangle((x0, y0), 2 * h, 2 * h, fill=False, ec="#ec4647", lw=1))
        axes[1, j].imshow(d[y0:y0 + 2 * h, x0:x0 + 2 * h], interpolation="nearest")
    fig.suptitle("Test-time degradations: the strongest level of each paper attack, and our two social-media chains",
                 x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig1_degradations")


# ------------------------------------------------------------------ figure 2: training curves
def fig_curves():
    runs = [r for r in RUNS if (ROOT / "runs" / r / "train_log.csv").exists()]
    if not runs:
        return
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3))
    for r in runs:
        lg = pd.read_csv(ROOT / "runs" / r / "train_log.csv")
        axes[0].plot(lg["epoch"] + 1, lg["loss"], color=RUNS[r][1], lw=2, label=RUNS[r][0])
    axes[0].set_title("Training loss (0.2 seg + 0.8 edge Dice)"); axes[0].set_xlabel("epoch")
    for ax, c in zip(axes[1:], ["clean", "social"]):
        for r in runs:
            p = ROOT / "runs" / r / "eval_curve.csv"
            if not p.exists():
                continue
            cv = pd.read_csv(p).query("condition == @c")
            ax.plot(cv["epoch"] + 1, cv["f1"], color=RUNS[r][1], lw=2, marker="o", ms=4.5, mec="white", mew=1.2)
            if len(cv):
                ax.annotate(SHORT[r], (cv["epoch"].iloc[-1] + 1, cv["f1"].iloc[-1]), xytext=(5, 0),
                            textcoords="offset points", va="center", fontsize=8.5, fontweight="bold")
        ax.set_title(f"CASIAv1 pixel-F1: {degrade.CONDITION_LABELS[c]}"); ax.set_xlabel("epoch")
        ax.set_ylim(0, None)
    axes[1].set_ylabel("pixel-F1")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(runs), bbox_to_anchor=(0.5, -0.1))
    fig.text(0.01, -0.16, "Monitoring only (bf16, every 3 epochs). Checkpoints are never selected on the test set: "
             "the final epoch is the reported model.", fontsize=8, color=TEXT2)
    fig.tight_layout()
    save(fig, "fig2_training_curves")


# ------------------------------------------------------------------ figure 3: per-level robustness curves
def fig_robustness(df):
    runs, dss = present(df), dsets(df)
    fams = {"jpeg": (["clean"] + [f"jpeg{q}" for q in degrade.PAPER_JPEG], ["none"] + [str(q) for q in degrade.PAPER_JPEG], "JPEG quality factor"),
            "blur": (["clean"] + [f"blur{k}" for k in degrade.PAPER_BLUR], ["0"] + [str(k) for k in degrade.PAPER_BLUR], "blur kernel size"),
            "noise": (["clean"] + [f"noise{v}" for v in degrade.PAPER_NOISE], ["0"] + [str(v) for v in degrade.PAPER_NOISE], "noise variance"),
            "scale": (["scale0.5", "scale0.75", "clean", "scale1.25", "scale1.5"], ["0.5", "0.75", "1", "1.25", "1.5"], "scale factor")}
    fig, axes = plt.subplots(len(dss), len(fams), figsize=(3.3 * len(fams), 2.75 * len(dss)), squeeze=False, sharey="row")
    for i, d in enumerate(dss):
        for j, (fam, (conds, ticks, xl)) in enumerate(fams.items()):
            ax = axes[i, j]
            for r in runs:
                y = [cond_mean(df, r, d, c) for c in conds]
                ax.plot(range(len(conds)), y, color=RUNS[r][1], lw=2, marker="o", ms=4.5, mec="white", mew=1)
            if fam == "scale":  # the paper reports per-level scale results (Table 13)
                py = [pref(d, c if c != "clean" else "clean") for c in conds]
                if np.sum(~np.isnan(py)) > 1:
                    ax.plot(range(len(conds)), py, color=PAPER_C, lw=1.5, ls="--", marker="D", ms=4)
            ax.set_xticks(range(len(conds)), ticks, fontsize=8)
            if i == len(dss) - 1:
                ax.set_xlabel(xl)
            if i == 0:
                ax.set_title(FAM_LABEL[fam])
            if j == 0:
                ax.set_ylabel(f"{DS_LABEL[d]}\npixel-F1")
    handles = [plt.Line2D([], [], color=RUNS[r][1], lw=2, marker="o", ms=5) for r in runs]
    handles.append(plt.Line2D([], [], color=PAPER_C, lw=1.5, ls="--", marker="D", ms=4))
    fig.legend(handles, [RUNS[r][0] for r in runs] + ["MAMQ-Net paper, full scale (Table 13)"], loc="lower center",
               ncol=len(handles), bbox_to_anchor=(0.5, -0.03), fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "fig3_robustness_curves")


# ------------------------------------------------------------------ figure 4: retention vs the paper
def retention_table(df):
    rows = []
    for d in dsets(df):
        pc = pref(d, "clean")
        for fam in ["jpeg", "blur", "noise"]:  # paper Tables 11-12
            pa = pref(d, f"{fam}_avg")
            rows.append({"dataset": d, "family": fam, "model": "paper", "clean": pc, "attacked": pa, "retention": pa / pc})
            for r in present(df):
                c, a = cond_mean(df, r, d, "clean"), family_mean(df, r, d, fam)
                rows.append({"dataset": d, "family": fam, "model": r, "clean": c, "attacked": a, "retention": a / c})
        if d in ("casia1", "columbia"):  # Table 13: mean of the 4 non-unit scale factors
            pa = np.nanmean([pref(d, f"scale{s}") for s in degrade.PAPER_SCALE])
            rows.append({"dataset": d, "family": "scale", "model": "paper", "clean": pc, "attacked": pa, "retention": pa / pc})
        for r in present(df):
            c, a = cond_mean(df, r, d, "clean"), family_mean(df, r, d, "scale")
            rows.append({"dataset": d, "family": "scale", "model": r, "clean": c, "attacked": a, "retention": a / c})
    return pd.DataFrame(rows)


def fig_retention(df):
    rt = retention_table(df)
    runs, dss = present(df), dsets(df)
    fams = ["jpeg", "blur", "noise"]  # scale excluded: the paper does not specify its rescaling procedure
    fig, axes = plt.subplots(1, len(dss), figsize=(3.4 * len(dss), 3.6), sharey=True, squeeze=False)
    for j, d in enumerate(dss):
        ax = axes[0, j]
        n = len(runs) + 1
        off = np.linspace(-0.3, 0.3, n)
        for k, m in enumerate(["paper"] + runs):
            s = rt[(rt.dataset == d) & (rt.model == m)].set_index("family").reindex(fams)
            col = PAPER_C if m == "paper" else RUNS[m][1]
            ax.scatter(np.arange(len(fams)) + off[k], s["retention"], s=42 if m != "paper" else 46,
                       marker="D" if m == "paper" else "o", color=col, edgecolor="white", linewidth=1, zorder=3)
        ax.axhline(1, color="#bdbdbd", lw=1)
        ax.set_xticks(range(len(fams)), ["JPEG", "Blur", "Noise"])
        ax.set_title(DS_LABEL[d])
        ax.grid(axis="x", visible=False)
    axes[0, 0].set_ylabel("retention = attacked F1 / clean F1")
    handles = [plt.Line2D([], [], color=PAPER_C, marker="D", ls="", ms=6)] + \
              [plt.Line2D([], [], color=RUNS[r][1], marker="o", ls="", ms=6) for r in runs]
    fig.legend(handles, ["MAMQ-Net paper (full scale)"] + [RUNS[r][0] for r in runs], loc="lower center",
               ncol=len(handles), bbox_to_anchor=(0.5, -0.07), fontsize=8.5)
    fig.text(0.01, 1.01, "Share of clean accuracy kept under each attack family (mean over the paper's attack levels). "
             "Less tied to training scale than raw F1, so a fairer comparison with the paper (trained on ~160× more images).\nRescaling is left out: the paper does not state how it rescales, and at ×0.5 our small model beats the full-scale one, so the procedures must differ (Table 3).", fontsize=8.3, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "fig4_retention_vs_paper")
    return rt


# ------------------------------------------------------------------ figure 5: gains over A with CIs
def boot_ci(x, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def per_image_family(df, run, ds):
    """Per-image score for each row label: clean, each family's mean over levels, each social chain."""
    s = df[(df.run == run) & (df.dataset == ds)]
    out = {"clean": s[s.condition == "clean"].set_index("image")["f1"]}
    for fam in ["jpeg", "blur", "noise", "scale"]:
        out[fam] = s[s.family == fam].groupby("image")["f1"].mean()
    for c in degrade.EXT_CONDITIONS:
        out[c] = s[s.condition == c].set_index("image")["f1"]
    return out


ROW_LABEL = {"clean": "Clean", "jpeg": "JPEG (mean of 6)", "blur": "Blur (mean of 6)", "noise": "Noise (mean of 6)",
             "scale": "Rescale (mean of 4)", "social": "Social ×0.75+QF70 (ours)", "social_heavy": "Social ×0.5+QF50 (ours)"}


def fig_delta(df):
    runs = [r for r in present(df) if r != "A_baseline"]
    if "A_baseline" not in set(df.run) or not runs:
        return None
    rows = []
    for d in dsets(df):
        base = per_image_family(df, "A_baseline", d)
        for r in runs:
            cur = per_image_family(df, r, d)
            for k in ROW_LABEL:
                diff = (cur[k] - base[k]).dropna().values
                if len(diff) == 0:
                    continue
                lo, hi = boot_ci(diff)
                rows.append({"run": r, "dataset": d, "row": k, "delta": diff.mean(), "lo": lo, "hi": hi, "n": len(diff),
                             "win_rate": float((diff > 0).mean()), "loss_rate": float((diff < 0).mean())})
    dd = pd.DataFrame(rows)
    keys = list(ROW_LABEL)
    fig, axes = plt.subplots(1, len(dsets(df)), figsize=(4.3 * len(dsets(df)), 4.0), sharey=True, squeeze=False)
    for j, d in enumerate(dsets(df)):
        ax = axes[0, j]
        ax.axvline(0, color="#9c9c9c", lw=1)
        off = np.linspace(-0.22, 0.22, len(runs)) if len(runs) > 1 else [0]
        for k, r in enumerate(runs):
            s = dd[(dd.run == r) & (dd.dataset == d)].set_index("row").reindex(keys)
            yy = np.arange(len(keys)) + off[k]
            ax.errorbar(s["delta"], yy, xerr=[s["delta"] - s["lo"], s["hi"] - s["delta"]], fmt="o", ms=5,
                        color=RUNS[r][1], elinewidth=1.6, capsize=0, mec="white", mew=1)
        ax.axhspan(4.5, 6.5, color="#f4f4f4", zorder=0)
        ax.set_yticks(range(len(keys)), [ROW_LABEL[k] for k in keys])
        ax.set_ylim(len(keys) - 0.5, -0.5)
        ax.set_title(DS_LABEL[d]); ax.set_xlabel("Δ pixel-F1 vs A (95% bootstrap CI)")
        ax.grid(axis="y", visible=False)
    handles = [plt.Line2D([], [], color=RUNS[r][1], marker="o", ls="", ms=6) for r in runs]
    fig.legend(handles, [RUNS[r][0] for r in runs], loc="lower center", ncol=len(runs), bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "fig5_gain_vs_baseline")
    return dd


# ------------------------------------------------------------------ table 5: one change at a time
STEPS = [("B_strongaug", "A_baseline", "B − A", "degradation training"),
         ("C0_pairedctrl", "B_strongaug", "C0 − B", "paired heavy view"),
         ("C_consistency", "C0_pairedctrl", "C − C0", "consistency loss"),
         ("C_consistency", "B_strongaug", "C − B", "paired view + loss"),
         ("D_dqtfilm", "B_strongaug", "D − B", "DQT-FiLM")]


def ablation_table(df):
    """Per-image paired differences between variants that differ by exactly one change."""
    have = set(df.run)
    steps = [st for st in STEPS if st[0] in have and st[1] in have]
    if "C0_pairedctrl" in have:  # C − B is only shown while the C0 control is missing
        steps = [st for st in steps if st[2] != "C − B"]
    if not steps:
        return
    rows, L = [], ["Effect of each change on its own: per-image paired difference in pixel-F1 between two variants that "
                   "differ only in that change (95% bootstrap CI). Bold: CI excludes 0. Single training seed; CIs cover "
                   "test-set sampling only." + ("" if "C0_pairedctrl" in have else
                   " C0 (the control that separates the paired view from the loss) is still running, so C is compared "
                   "with B, and that difference combines both."), ""]
    for d in dsets(df):
        L += [f"**{DS_LABEL[d]}**", "",
              "| Condition | " + " | ".join(f"{lab} ({what})" for _, _, lab, what in steps) + " |",
              "|---|" + "---:|" * len(steps)]
        per = {r: per_image_family(df, r, d) for r in {x for st in steps for x in st[:2]}}
        for k, lab in ROW_LABEL.items():
            cells = []
            for new, old, name, what in steps:
                diff = (per[new][k] - per[old][k]).dropna().values
                lo, hi = boot_ci(diff)
                txt = f"{diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
                cells.append(f"**{txt}**" if lo > 0 or hi < 0 else txt)
                rows.append({"step": name, "dataset": d, "row": k, "delta": diff.mean(), "lo": lo, "hi": hi})
            L.append(f"| {lab} | " + " | ".join(cells) + " |")
        L.append("")
    write_table("T5_one_change_at_a_time", "\n".join(L).replace("-0.", "−0.").replace("+0.", "+0."), pd.DataFrame(rows))


# ------------------------------------------------------------------ figure 6: qualitative grid
def fig_qualitative(conds=("clean", "social_heavy")):
    import torch
    from PIL import Image

    from mamqx.data import ForgeryDataset, load_list
    from mamqx.evaluate import DATA_ROOT, LISTS, load_run
    runs = [r for r in RUNS if (ROOT / "runs" / r / "model_final.pt").exists()]
    if not runs:
        return
    items = load_list(LISTS / "casia1.json", DATA_ROOT)
    pick = [items[i] for i in (12, 455, 610, 880)]
    preds = {}
    for r in runs:
        model, cfg = load_run(ROOT / "runs" / r)
        model.eval()
        for c in conds:
            ds = ForgeryDataset(pick, condition=c)
            for i in range(len(pick)):
                b = ds[i]
                with torch.no_grad():
                    out = model(b["image"][None].cuda(), b["mask"][None].cuda(), b["edge_mask"][None].cuda(),
                                qt=b["qt"][None].cuda() if cfg.get("dqt_film") else None)
                preds[(r, c, i)] = out["pred"][0, 0].float().cpu().numpy()
        del model; torch.cuda.empty_cache()
    cols = 2 + len(runs)
    fig, axes = plt.subplots(len(pick) * len(conds), cols, figsize=(1.7 * cols, 1.75 * len(pick) * len(conds)))
    for i, (ip, mp) in enumerate(pick):
        img = np.asarray(Image.open(ip).convert("RGB")); gt = np.asarray(Image.open(mp).convert("L")) > 127
        for k, c in enumerate(conds):
            row = i * len(conds) + k
            axes[row, 0].imshow(degrade.apply_condition(img, c, seed=1).image)
            axes[row, 1].imshow(gt, cmap="gray")
            axes[row, 0].set_ylabel("clean" if c == "clean" else "×0.5+QF50", fontsize=8)
            for j, r in enumerate(runs):
                axes[row, 2 + j].imshow(preds[(r, c, i)], cmap="gray", vmin=0, vmax=1)
    for j, t in enumerate(["Input", "Ground truth"] + [SHORT[r] for r in runs]):
        axes[0, j].set_title(t, fontsize=9.5)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("Predicted tamper probability on CASIAv1 (row pairs: clean / social heavy)", x=0.01, ha="left",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig6_qualitative")


# ------------------------------------------------------------------ tables
def tables(df, rt, dd):
    runs, dss = present(df), dsets(df)
    dl = [DS_LABEL[d] for d in dss]
    mv = mvss_ref().set_index("model")

    # T1 - clean localisation, paper Table 1 layout, with same-training-data references
    L = ["Pixel-level F1 on clean test images (threshold 0.5, mean over tampered images), as in the paper's Table 1. "
         "Bold: best of our variants. Protocol-MVSS rows: IMDL-BenCo Table 3, same training set and evaluator.",
         "", "| Model | Training data | Epochs | " + " | ".join(dl) + " | Avg |", "|---|---|---:|" + "---:|" * (len(dss) + 1)]
    pv = [pref(d, "clean") for d in dss]
    L.append(f"| MAMQ-Net, paper (Table 1) | Protocol-CAT, 826k images | 150 | " + " | ".join(f3(v) for v in pv) + f" | {f3(np.mean(pv))} |")
    for m in ["TruFor", "IML-ViT", "CAT-Net", "MVSS-Net"]:
        v = [float(mv.loc[m, d]) for d in dss]
        L.append(f"| {m} (IMDL-BenCo, Protocol-MVSS) | CASIAv2, 5k images | {int(float(mv.loc[m, 'epochs']))} | " + " | ".join(f3(x) for x in v) + f" | {f3(np.mean(v))} |")
    allv = {r: [cond_mean(df, r, d, "clean") for d in dss] for r in runs}
    best = [max(allv[r][i] for r in runs) for i in range(len(dss))]
    for r in runs:
        cells = [f"**{f3(v)}**" if v == best[i] else f3(v) for i, v in enumerate(allv[r])]
        L.append(f"| **{RUNS[r][0].strip()}** (ours) | CASIAv2, 5k images | 15 | " + " | ".join(cells) + f" | {f3(np.mean(allv[r]))} |")
    L += ["", "AUC and IoU on clean images (paper: Table 1 AUC, Table 8 IoU).", "",
          "| Model | " + " | ".join(f"{x} AUC" for x in dl) + " | " + " | ".join(f"{x} IoU" for x in dl) + " |",
          "|---|" + "---:|" * (2 * len(dss))]
    L.append("| MAMQ-Net, paper | " + " | ".join(f3(pref(d, "clean", "auc")) for d in dss) + " | "
             + " | ".join(f3(pref(d, "clean", "iou")) for d in dss) + " |")
    for r in runs:
        L.append(f"| {SHORT[r]} | " + " | ".join(f3(cond_mean(df, r, d, "clean", "auc")) for d in dss) + " | "
                 + " | ".join(f3(cond_mean(df, r, d, "clean", "iou")) for d in dss) + " |")
    write_table("T1_clean_vs_paper", "\n".join(L))

    # T2 - attacks, paper Tables 11/12 layout + retention
    L = ["Average pixel-F1 over the paper's attack levels (JPEG QF 100–50, blur k 3–23, noise var 3–23), as in "
         "the paper's Tables 11–12; in brackets, retention = attacked F1 / clean F1.", "",
         "| Model | " + " | ".join(f"{x} {f}" for x in dl for f in ("JPEG", "Blur", "Noise")) + " |",
         "|---|" + "---:|" * (3 * len(dss))]
    def cell(m, d, fam):
        s = rt[(rt.model == m) & (rt.dataset == d) & (rt.family == fam)]
        return (float(s.attacked.iloc[0]), float(s.retention.iloc[0])) if len(s) else (np.nan, np.nan)
    L.append("| MAMQ-Net, paper (full scale) | " + " | ".join(
        f"{f3(a)} ({r_:.2f})" for d in dss for a, r_ in [cell("paper", d, f) for f in ("jpeg", "blur", "noise")]) + " |")
    for r in runs:
        L.append(f"| {RUNS[r][0].strip()} | " + " | ".join(
            f"{f3(a)} ({r_:.2f})" for d in dss for a, r_ in [cell(r, d, f) for f in ("jpeg", "blur", "noise")]) + " |")
    write_table("T2_attacks_vs_paper", "\n".join(L), rt)

    # T3 - scale, paper Table 13 layout
    sc = ["scale0.5", "scale0.75", "clean", "scale1.25", "scale1.5"]
    sd = [d for d in ("casia1", "columbia") if d in dss]
    L = ["Pixel-F1 under rescaling, as in the paper's Table 13 (Avg = mean of the five factors, ×1 included). "
         "Caution: the paper does not state its rescaling procedure; ours resizes by the factor (bilinear) before the "
         "standard 512 resize. Our ×0.5 scores exceed the full-scale paper model, so the two procedures evidently "
         "differ, and these rows are not compared with the paper.", "",
         "| Model | " + " | ".join(f"{DS_LABEL[d]} {s}" for d in sd for s in ("0.5", "0.75", "1", "1.25", "1.5", "Avg")) + " |",
         "|---|" + "---:|" * (6 * len(sd))]
    def srow(getter):
        out = []
        for d in sd:
            v = [getter(d, c) for c in sc]
            out += [f3(x) for x in v] + [f3(np.mean(v))]
        return out
    L.append("| MAMQ-Net, paper (full scale) | " + " | ".join(srow(lambda d, c: pref(d, c))) + " |")
    for r in runs:
        L.append(f"| {RUNS[r][0].strip()} | " + " | ".join(srow(lambda d, c, r=r: cond_mean(df, r, d, c))) + " |")
    write_table("T3_scale_vs_paper", "\n".join(L))

    # T4 - variants head to head: every row of the gain figure, with CI and win rate
    if dd is not None and len(dd):
        L = ["Change in pixel-F1 relative to A (per-image paired differences; 95% bootstrap CI; win rate = share of "
             "images where the variant beats A; ties, often both 0, make up the rest). Bold: CI excludes 0. "
             "CIs cover test-set sampling only; with a single training seed, run-to-run variance is not included.", ""]
        for d in dss:
            L += [f"**{DS_LABEL[d]}**", "", "| Condition | A | " + " | ".join(f"Δ{SHORT[r]} [95% CI] (win %)" for r in runs if r != "A_baseline") + " |",
                  "|---|---:|" + "---:|" * (len(runs) - 1)]
            base = per_image_family(df, "A_baseline", d)
            for k, lab in ROW_LABEL.items():
                cells = []
                for r in [x for x in runs if x != "A_baseline"]:
                    s = dd[(dd.run == r) & (dd.dataset == d) & (dd.row == k)]
                    if not len(s):
                        cells.append("–"); continue
                    s = s.iloc[0]
                    txt = f"{s.delta:+.3f} [{s.lo:+.3f}, {s.hi:+.3f}] ({100 * s.win_rate:.0f}%)"
                    cells.append(f"**{txt}**" if s.lo > 0 or s.hi < 0 else txt)
                L.append(f"| {lab} | {f3(float(base[k].mean()))} | " + " | ".join(cells) + " |")
            L.append("")
        write_table("T4_variants_vs_A", "\n".join(L), dd)

# ------------------------------------------------------------------ figure 7: every one-change effect in one view
def fig_effect_matrix():
    """T5 as one matrix: rows are attack groups, column blocks are the single changes, one column per test set.
    Blue: the change raised F1; red: it lowered F1. Pale grey cells have a 95% CI that includes 0."""
    t5 = pd.read_csv(TAB / "T5_one_change_at_a_time.csv")
    what = {s[2]: s[3] for s in STEPS}
    steps = [s for s in ("B − A", "C0 − B", "C − C0", "D − B") if s in set(t5.step)]
    ds = [d for d in ("casia1", "columbia", "coverage") if d in set(t5.dataset)]
    rows, lim = list(ROW_LABEL), 0.20
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "div", ["#c62f30", "#ec4647", "#f6a3a3", "#efefef", "#9cc4f2", "#257de0", "#1b5fae"])
    fig, axes = plt.subplots(1, len(steps), figsize=(2.05 * len(steps) + 1.7, 3.9), sharey=True,
                             gridspec_kw={"wspace": 0.06})
    axes = np.atleast_1d(axes)
    for ax, st in zip(axes, steps):
        sub = t5[t5.step == st].set_index(["dataset", "row"])
        for i, r in enumerate(rows):
            for j, d in enumerate(ds):
                q = sub.loc[(d, r)]
                v, sig = q.delta, (q.lo > 0 or q.hi < 0)
                col = cmap(0.5 + 0.5 * np.clip(v / lim, -1, 1)) if sig else "#f1f1f1"
                ax.add_patch(matplotlib.patches.Rectangle((j + 0.04, i + 0.04), 0.92, 0.92, color=col, lw=0))
                ax.text(j + 0.5, i + 0.5, "0.00" if abs(v) < 0.005 else f"{v:+.2f}".replace("-", "−"), ha="center", va="center", fontsize=8.3,
                        color="white" if sig and abs(v) > 0.09 else (TEXT if sig else "#9a9a9a"),
                        fontweight="bold" if sig else "normal")
        ax.set_xlim(0, len(ds))
        ax.set_ylim(len(rows), 0)
        ax.set_xticks(np.arange(len(ds)) + 0.5, [{"casia1": "CAS", "columbia": "COL", "coverage": "COV"}[d] for d in ds],
                      fontsize=8.5)
        ax.tick_params(length=0)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"{st}\n{what[st]}", fontsize=9.5, pad=6)
    axes[0].set_yticks(np.arange(len(rows)) + 0.5, [ROW_LABEL[r] for r in rows], fontsize=8.5)
    sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(-lim, lim), cmap=cmap)
    cb = fig.colorbar(sm, ax=axes, fraction=0.025, pad=0.015, ticks=[-0.2, -0.1, 0, 0.1, 0.2])
    cb.ax.set_yticklabels(["−0.20", "−0.10", "0", "+0.10", "+0.20"], fontsize=7.5)
    cb.set_label("change in pixel-F1", fontsize=8, color=TEXT2)
    cb.outline.set_visible(False)
    save(fig, "fig7_effect_matrix")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    want = lambda k: a.only is None or k in a.only  # noqa: E731
    if want("conditions"):
        fig_conditions()
    if want("curves"):
        fig_curves()
    df = load_results()
    if df is not None:
        rt = fig_retention(df) if (want("retention") or want("tables")) else None
        if want("robustness"):
            fig_robustness(df)
        dd = fig_delta(df) if (want("delta") or want("tables")) else None
        if want("tables"):
            tables(df, rt, dd)
            ablation_table(df)
        if want("tables") or want("matrix"):
            fig_effect_matrix()
    if want("qualitative"):
        fig_qualitative()
