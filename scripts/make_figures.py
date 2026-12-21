"""Make every figure and table of the report from results/ and runs/.

Usage (repo root): python scripts/make_figures.py [--only conditions curves robustness delta qualitative tables]
Outputs: figures/*.png (+ .svg), results/tables/*.md and *.csv.

Style: light surface, the reference categorical order (blue, orange, aqua, yellow) by variant,
2 px lines, >= 8 px markers, recessive grid, a legend plus direct labels at line ends.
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
FIG, TAB, RES = ROOT / "figures", ROOT / "results" / "tables", ROOT / "results"
FIG.mkdir(exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)

RUNS = {  # id -> (label, colour)
    "A_baseline": ("A  Baseline (faithful)", "#257de0"),
    "B_strongaug": ("B  + degradation training", "#f47230"),
    "C_consistency": ("C  + query consistency", "#00b894"),
    "D_dqtfilm": ("D  + DQT-FiLM", "#f2a600"),
}
SHORT = {"A_baseline": "A", "B_strongaug": "B", "C_consistency": "C", "D_dqtfilm": "D"}
DS_LABEL = {"casia1": "CASIAv1", "columbia": "Columbia", "coverage": "COVERAGE"}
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


def present_runs(df):
    return [r for r in RUNS if r in set(df["run"])]


# ------------------------------------------------------------------ 1. degradation examples
def fig_conditions():
    from PIL import Image

    from mamqx import degrade
    items = json.loads((ROOT / "data_lists" / "casia1.json").read_text())
    img_p, m_p = items[455]
    img = np.asarray(Image.open(ROOT / "data" / "extract" / img_p).convert("RGB"))
    m = np.asarray(Image.open(ROOT / "data" / "extract" / m_p).convert("L")) > 127
    conds = ["clean", "jpeg70", "jpeg50", "scale0.5", "social", "blur7", "noise11"]
    fig, axes = plt.subplots(2, len(conds) + 1, figsize=(2.0 * (len(conds) + 1), 4.3),
                             gridspec_kw={"height_ratios": [1, 1]})
    # zoom crop around the tampered region to make artefacts visible
    ys, xs = np.where(m)
    cy, cx = int(ys.mean()), int(xs.mean())
    h = 48
    y0, x0 = np.clip(cy - h, 0, img.shape[0] - 2 * h), np.clip(cx - h, 0, img.shape[1] - 2 * h)
    for ax in axes.ravel():
        ax.axis("off")
    axes[0, 0].imshow(m, cmap="gray"); axes[0, 0].set_title("Ground truth", fontsize=9)
    axes[1, 0].text(0.5, 0.5, "enlarged crop\n(tampered\nregion)", ha="center", va="center", color=TEXT2,
                    transform=axes[1, 0].transAxes)
    for j, c in enumerate(conds, 1):
        d = degrade.apply_condition(img, c, seed=1).image
        axes[0, j].imshow(d); axes[0, j].set_title(degrade.CONDITION_LABELS[c], fontsize=9)
        axes[0, j].add_patch(plt.Rectangle((x0, y0), 2 * h, 2 * h, fill=False, ec="#ec4647", lw=1))
        axes[1, j].imshow(d[y0:y0 + 2 * h, x0:x0 + 2 * h], interpolation="nearest")
    fig.suptitle("Test-time degradations (CASIAv1 sample); the red box is enlarged below", x=0.01, ha="left",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig1_degradations")


# ------------------------------------------------------------------ 2. training curves
def fig_curves():
    runs = [r for r in RUNS if (ROOT / "runs" / r / "train_log.csv").exists()]
    if not runs:
        return
    conds = ["clean", "jpeg50", "social"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
    ax = axes[0]
    for r in runs:
        lg = pd.read_csv(ROOT / "runs" / r / "train_log.csv")
        ax.plot(lg["epoch"] + 1, lg["loss"], color=RUNS[r][1], lw=2, label=RUNS[r][0])
    ax.set_title("Training loss (seg+edge dice)"); ax.set_xlabel("epoch"); ax.set_ylabel("loss")
    for k, c in enumerate(conds, 1):
        ax = axes[k]
        for r in runs:
            p = ROOT / "runs" / r / "eval_curve.csv"
            if not p.exists():
                continue
            cv = pd.read_csv(p).query("condition == @c")
            ax.plot(cv["epoch"] + 1, cv["f1"], color=RUNS[r][1], lw=2, marker="o", ms=4.5,
                    mec="white", mew=1.2)
            if len(cv):
                ax.annotate(SHORT[r], (cv["epoch"].iloc[-1] + 1, cv["f1"].iloc[-1]), xytext=(5, 0),
                            textcoords="offset points", va="center", fontsize=8.5, color=TEXT,
                            fontweight="bold")
        ax.set_title(f"CASIAv1 pixel-F1 · {c}"); ax.set_xlabel("epoch"); ax.set_ylim(0, None)
    axes[1].set_ylabel("pixel-F1")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(runs), bbox_to_anchor=(0.5, -0.08))
    fig.text(0.01, 1.0, "Monitoring curves (test set observed only; the final epoch is always the reported model)",
             fontsize=8.5, color=TEXT2, ha="left")
    fig.tight_layout()
    save(fig, "fig2_training_curves")


# ------------------------------------------------------------------ helpers on results
def load_results():
    p = RES / "per_image"
    if not p.exists():
        return None
    return pd.concat([pd.read_csv(f) for f in sorted(p.glob("*.csv"))])


def boot_ci(diff, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), (n, len(diff)))
    m = diff[idx].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


# ------------------------------------------------------------------ 3. robustness curves
def fig_robustness(df):
    runs = present_runs(df)
    dsets = [d for d in DS_LABEL if d in set(df["dataset"])]
    summ = df.groupby(["run", "dataset", "condition"])["f1"].mean()
    series = {"JPEG quality factor": (["clean", "jpeg90", "jpeg70", "jpeg50"], ["orig", "90", "70", "50"]),
              "Rescale factor": (["clean", "scale0.75", "scale0.5"], ["1.0", "0.75", "0.5"])}
    fig, axes = plt.subplots(len(series), len(dsets), figsize=(3.6 * len(dsets), 5.8), squeeze=False)
    for i, (xlabel, (conds, ticks)) in enumerate(series.items()):
        for j, d in enumerate(dsets):
            ax = axes[i, j]
            for r in runs:
                y = [summ.get((r, d, c), np.nan) for c in conds]
                ax.plot(range(len(conds)), y, color=RUNS[r][1], lw=2, marker="o", ms=5.5, mec="white", mew=1.2)
                ax.annotate(SHORT[r], (len(conds) - 1, y[-1]), xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=8.5, fontweight="bold")
            ax.set_xticks(range(len(conds)), ticks); ax.set_xlim(-0.2, len(conds) - 0.6)
            ax.set_xlabel(xlabel)
            if i == 0:
                ax.set_title(DS_LABEL[d])
            if j == 0:
                ax.set_ylabel("pixel-F1")
    handles = [plt.Line2D([], [], color=RUNS[r][1], lw=2, marker="o", ms=5.5, mec="white") for r in runs]
    fig.legend(handles, [RUNS[r][0] for r in runs], loc="lower center", ncol=len(runs), bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "fig3_robustness_curves")


# ------------------------------------------------------------------ 4. gains vs baseline with CIs
def fig_delta(df):
    from mamqx.degrade import CONDITION_LABELS, CONDITIONS
    runs = [r for r in present_runs(df) if r != "A_baseline"]
    if "A_baseline" not in set(df["run"]) or not runs:
        return None
    dsets = [d for d in DS_LABEL if d in set(df["dataset"])]
    base = df[df.run == "A_baseline"].set_index(["dataset", "condition", "image"])["f1"]
    rows = []
    for r in runs:
        cur = df[df.run == r].set_index(["dataset", "condition", "image"])["f1"]
        for d in dsets:
            for c in CONDITIONS:
                try:
                    diff = (cur.loc[(d, c)] - base.loc[(d, c)]).dropna().values
                except KeyError:
                    continue
                lo, hi = boot_ci(diff)
                rows.append({"run": r, "dataset": d, "condition": c, "delta": diff.mean(), "lo": lo, "hi": hi,
                             "n": len(diff), "win_rate": float((diff > 0).mean())})
    dd = pd.DataFrame(rows)
    dd.to_csv(TAB / "delta_vs_A.csv", index=False)
    fig, axes = plt.subplots(1, len(dsets), figsize=(4.2 * len(dsets), 4.4), sharey=True, squeeze=False)
    conds = list(CONDITIONS)
    for j, d in enumerate(dsets):
        ax = axes[0, j]
        ax.axvline(0, color="#9c9c9c", lw=1)
        off = np.linspace(-0.22, 0.22, len(runs))
        for k, r in enumerate(runs):
            s = dd[(dd.run == r) & (dd.dataset == d)].set_index("condition").reindex(conds)
            yy = np.arange(len(conds)) + off[k]
            ax.errorbar(s["delta"], yy, xerr=[s["delta"] - s["lo"], s["hi"] - s["delta"]], fmt="o", ms=5.5,
                        color=RUNS[r][1], ecolor=RUNS[r][1], elinewidth=1.6, capsize=0, mec="white", mew=1)
        ax.set_yticks(range(len(conds)), [CONDITION_LABELS[c] for c in conds])
        ax.invert_yaxis(); ax.set_title(DS_LABEL[d]); ax.set_xlabel("Δ pixel-F1 vs A (95% bootstrap CI)")
        ax.grid(axis="y", visible=False)
    handles = [plt.Line2D([], [], color=RUNS[r][1], marker="o", ls="", ms=6) for r in runs]
    fig.legend(handles, [RUNS[r][0] for r in runs], loc="lower center", ncol=len(runs), bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "fig4_gain_vs_baseline")
    return dd


# ------------------------------------------------------------------ 5. qualitative grid
def fig_qualitative(n_images=4, conds=("clean", "social")):
    import torch
    from PIL import Image

    from mamqx import degrade
    from mamqx.data import ForgeryDataset, load_list
    from mamqx.evaluate import DATA_ROOT, LISTS, load_run
    runs = [r for r in RUNS if (ROOT / "runs" / r / "model_final.pt").exists()]
    if not runs:
        return
    items = load_list(LISTS / "casia1.json", DATA_ROOT)
    pick = [items[i] for i in (12, 455, 610, 880)][:n_images]
    preds = {}
    for r in runs:
        model, cfg = load_run(ROOT / "runs" / r)
        for c in conds:
            ds = ForgeryDataset(pick, condition=c)
            for i in range(len(pick)):
                b = ds[i]
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(b["image"][None].cuda(), b["mask"][None].cuda(), b["edge_mask"][None].cuda(),
                                qt=b["qt"][None].cuda() if cfg.get("dqt_film") else None)
                preds[(r, c, i)] = out["pred"][0, 0].float().cpu().numpy()
        del model; torch.cuda.empty_cache()
    cols = 2 + len(runs)
    fig, axes = plt.subplots(len(pick) * len(conds), cols, figsize=(1.75 * cols, 1.8 * len(pick) * len(conds)))
    for i, (ip, mp) in enumerate(pick):
        img = np.asarray(Image.open(ip).convert("RGB")); gt = np.asarray(Image.open(mp).convert("L")) > 127
        for k, c in enumerate(conds):
            row = i * len(conds) + k
            d = degrade.apply_condition(img, c, seed=1).image
            axes[row, 0].imshow(d); axes[row, 1].imshow(gt, cmap="gray")
            axes[row, 0].set_ylabel(degrade.CONDITION_LABELS[c], fontsize=8, rotation=90)
            for j, r in enumerate(runs):
                axes[row, 2 + j].imshow(preds[(r, c, i)], cmap="gray", vmin=0, vmax=1)
    for j, t in enumerate(["Input", "Ground truth"] + [SHORT[r] for r in runs]):
        axes[0, j].set_title(t, fontsize=9.5)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("Predicted tamper probability on CASIAv1 (rows: clean / social-media degradation)", x=0.01,
                 ha="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig5_qualitative")


# ------------------------------------------------------------------ tables
def tables(df, dd):
    from mamqx.degrade import CONDITION_LABELS, CONDITIONS
    runs = present_runs(df)
    summ = df.groupby(["run", "dataset", "condition"])[["f1", "iou", "auc"]].mean().reset_index()
    summ.to_csv(TAB / "summary_long.csv", index=False)
    lines = []
    for d in [x for x in DS_LABEL if x in set(df["dataset"])]:
        lines.append(f"\n**{DS_LABEL[d]}** (n = {df[(df.dataset == d)]['image'].nunique()}) - pixel-F1; best per row in bold\n")
        lines.append("| Condition | " + " | ".join(SHORT[r] for r in runs) + " |")
        lines.append("|---|" + "---:|" * len(runs))
        for c in CONDITIONS:
            vals = [summ.query("run==@r and dataset==@d and condition==@c")["f1"] for r in runs]
            vals = [float(v.iloc[0]) if len(v) else np.nan for v in vals]
            best = np.nanmax(vals)
            cells = [f"**{v:.3f}**" if v == best else f"{v:.3f}" for v in vals]
            lines.append(f"| {CONDITION_LABELS[c]} | " + " | ".join(cells) + " |")
        # robustness average (all non-clean conditions)
        avg = [summ.query("run==@r and dataset==@d and condition!='clean'")["f1"].mean() for r in runs]
        best = np.nanmax(avg)
        lines.append("| *Mean of 8 degraded* | " + " | ".join(f"**{v:.3f}**" if v == best else f"{v:.3f}" for v in avg) + " |")
    (TAB / "main_f1.md").write_text("\n".join(lines).strip() + "\n")
    # compact all-metric table: clean and mean-degraded
    comp = []
    for r in runs:
        for d in [x for x in DS_LABEL if x in set(df["dataset"])]:
            s = summ.query("run==@r and dataset==@d")
            cl, dg = s[s.condition == "clean"], s[s.condition != "clean"]
            comp.append({"Variant": SHORT[r], "Dataset": DS_LABEL[d],
                         "F1 clean": cl.f1.iloc[0], "IoU clean": cl.iou.iloc[0], "AUC clean": cl.auc.iloc[0],
                         "F1 degraded": dg.f1.mean(), "IoU degraded": dg.iou.mean(), "AUC degraded": dg.auc.mean()})
    comp = pd.DataFrame(comp)
    comp.to_csv(TAB / "compact_metrics.csv", index=False)
    (TAB / "compact_metrics.md").write_text(comp.to_markdown(index=False, floatfmt=".3f") + "\n")
    print("wrote results/tables/main_f1.md, compact_metrics.md")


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
    dd = None
    if df is not None:
        if want("robustness"):
            fig_robustness(df)
        if want("delta") or want("tables"):
            dd = fig_delta(df)
        if want("tables"):
            tables(df, dd)
    if want("qualitative"):
        fig_qualitative()
