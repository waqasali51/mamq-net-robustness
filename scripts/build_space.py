"""Assemble the static Hugging Face Space (the public demo) in build/space/ (nothing is uploaded).

Usage (repo root):
  python scripts/make_gallery.py --per-dataset 10 --side 256 --out build/space_gallery \
      --conds clean jpeg70 jpeg50 blur11 noise23 social social_heavy
  python scripts/build_space.py
  hf upload <user>/mamq-net-robustness build/space . --repo-type space

One HTML page (space/template.html) with every number embedded, plus the gallery strips and the method
figure. Inputs: results/summary.csv, results/tables/T5_one_change_at_a_time.csv,
results/tables/T2_attacks_vs_paper.csv, results/reference_protocol_mvss.csv, results/paper_reference.csv,
the gallery folder above, and the text blocks in space/text.html (<!-- @KEY --> sections).
"""
import json
import re
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path.cwd()
OUT = ROOT / "build" / "space"
GAL = ROOT / "build" / "space_gallery"
RESULTS_URL = "https://github.com/waqasali51/mamq-net-robustness/tree/main/results"
REPO_URL = "https://github.com/waqasali51/mamq-net-robustness"

ORDER = ["A_baseline", "B_strongaug", "C0_pairedctrl", "C_consistency", "D_dqtfilm"]
NAMES = {"A_baseline": "A · paper's model", "B_strongaug": "B · degradation training",
         "C0_pairedctrl": "C0 · paired views", "C_consistency": "C · + consistency loss",
         "D_dqtfilm": "D · + DQT-FiLM"}
COLORS = {"A_baseline": "#257de0", "B_strongaug": "#f47230", "C0_pairedctrl": "#00b894",
          "C_consistency": "#f2a600", "D_dqtfilm": "#ee7fac"}
VARIANTS = [
    ("A_baseline", "A", "The paper's model, faithfully reproduced",
     "Upstream code and the authors' training augmentations, unchanged, on our smaller budget.",
     "Reference point for everything else."),
    ("B_strongaug", "B", "Degradation-aware training",
     "A, with training-time degradations matched to the test attacks: rescaling ×0.5–1.5 and JPEG quality 50–100 "
     "applied to 60% of training images.",
     "B − A: what plain data augmentation buys. The strong baseline any new idea must beat."),
    ("C0_pairedctrl", "C0", "Paired views (control)",
     "B, plus a second, heavily degraded copy of every training image (×0.5–0.8, then JPEG 45–60); both copies "
     "are trained on the mask.",
     "C0 − B: the effect of the extra degraded view alone, so the loss in C is not credited with it."),
    ("C_consistency", "C", "Our idea 1: compression-invariant query loss",
     "C0, plus a loss that pulls the tamper queries Q1–Q4 of the degraded copy towards those of the clean copy "
     "(cosine after centring by the batch mean, weight 0.5).",
     "C − C0: the consistency loss on its own."),
    ("D_dqtfilm", "D", "Our idea 2: DQT-FiLM",
     "B, with the image's JPEG quantisation tables (DQT) fed through a small network that scales and shifts the "
     "noise-branch features (FiLM), initialised to do nothing.",
     "D − B: whether telling the model how the image was compressed helps."),
]
STEP_RUN = {"B − A": "B_strongaug", "C0 − B": "C0_pairedctrl", "C − C0": "C_consistency",
            "C − B": "C_consistency", "D − B": "D_dqtfilm"}
STEP_WHAT = {"B − A": "degradation training", "C0 − B": "paired degraded view",
             "C − C0": "consistency loss", "C − B": "paired view + loss", "D − B": "DQT-FiLM"}
MVSS_SHOW = ["TruFor", "IML-ViT", "CAT-Net", "MVSS-Net"]


def blocks():
    s = (ROOT / "space" / "text.html").read_text(encoding="utf-8")
    return {k: v.strip() for k, v in re.findall(r"<!-- @(\w+) -->\n(.*?)(?=\n<!-- @|\Z)", s, re.S)}


def main():
    summ = pd.read_csv(ROOT / "results" / "summary.csv")
    runs = [r for r in ORDER if r in set(summ.run)]
    summary = {r: {d: dict(zip(g.condition, g.f1.round(4))) for d, g in summ[summ.run == r].groupby("dataset")}
               for r in runs}

    t5 = pd.read_csv(ROOT / "results" / "tables" / "T5_one_change_at_a_time.csv")
    steps = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()} for row in t5.to_dict("records")]

    ref = pd.read_csv(ROOT / "results" / "reference_protocol_mvss.csv", comment="#")
    paper = pd.read_csv(ROOT / "results" / "paper_reference.csv")
    pc = paper[(paper.condition == "clean") & (paper.metric == "f1")].drop_duplicates(["dataset"])
    clean = [{"model": "MAMQ-Net, paper (full scale)", "train": "826k", "ours": False,
              **dict(zip(pc.dataset, pc.value))}]
    for m in MVSS_SHOW:
        r = ref[ref.model == m].iloc[0]
        clean.append({"model": f"{m} (same data)", "train": "5k", "ours": False,
                      "casia1": r.casia1, "columbia": r.columbia, "coverage": r.coverage})
    for r in runs:
        clean.append({"model": NAMES[r], "train": "5k", "ours": True, "run": r,
                      **{d: summary[r][d]["clean"] for d in ("casia1", "columbia", "coverage")}})

    t2 = pd.read_csv(ROOT / "results" / "tables" / "T2_attacks_vs_paper.csv")
    cols = [("casia1", "jpeg"), ("casia1", "blur"), ("casia1", "noise"),
            ("columbia", "jpeg"), ("columbia", "blur"), ("columbia", "noise")]
    retention = []
    for m, name, ours in [("paper", "MAMQ-Net, paper", False)] + [(r, NAMES[r], True) for r in runs]:
        vals = []
        for d, f in cols:
            hit = t2[(t2.dataset == d) & (t2.family == f) & (t2.model == m)]
            vals.append(round(float(hit.retention.iloc[0]), 3) if len(hit) else None)
        retention.append({"model": name, "ours": ours, "run": m, "vals": vals})

    gal = json.loads((GAL / "gallery.json").read_text(encoding="utf-8"))
    gal["runs"] = [r for r in ORDER if r in gal["runs"]]

    data = {"runs": runs, "names": NAMES, "colors": COLORS, "summary": summary, "steps": steps,
            "stepRun": STEP_RUN, "stepWhat": STEP_WHAT, "clean": clean, "retention": retention, "gallery": gal,
            "variants": [dict(run=r, tag=t, name=n, what=w, iso=i) for r, t, n, w, i in VARIANTS if r in runs]}

    OUT.mkdir(parents=True, exist_ok=True)  # emptied in place: a local preview server may hold the folder open
    for f in OUT.iterdir():
        shutil.rmtree(f) if f.is_dir() else f.unlink()
    (OUT / "gallery").mkdir()
    (OUT / "figures").mkdir()
    for f in GAL.glob("*.jpg"):
        shutil.copy(f, OUT / "gallery" / f.name)
    shutil.copy(ROOT / "figures" / "fig0_pipeline.png", OUT / "figures" / "fig0_pipeline.png")

    txt = blocks()
    page = (ROOT / "space" / "template.html").read_text(encoding="utf-8")
    page = page.replace("{{data}}", json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))
    page = page.replace("{{status}}", txt["status"]).replace("{{takeaways}}", txt["takeaways"])
    page = page.replace("{{results_link}}", f'<a href="{RESULTS_URL}">results/ in the repository</a>')
    page = page.replace("{{repo_link}}", f'<a href="{REPO_URL}">GitHub</a>')
    left = re.findall(r"\{\{\w+\}\}", page)
    assert not left, f"unfilled placeholders: {left}"
    (OUT / "index.html").write_text(page, encoding="utf-8")

    (OUT / "README.md").write_text(f"""---
title: MAMQ-Net robustness explorer
emoji: 🔍
colorFrom: pink
colorTo: indigo
sdk: static
pinned: false
license: mit
short_description: Forgery localisation under JPEG, blur and recompression
---

Interactive results of a small-scale reproduction and ablation of MAMQ-Net (NeurIPS 2026), an image-forgery
localisation model, under JPEG compression, blur, noise and social-media style recompression. Five variants
trained on CASIAv2 and evaluated with the authors' IMDLBenCo protocol; two new ideas (DQT-FiLM conditioning and
a compression-invariant query consistency loss) are compared one change at a time.

Code, result tables and reproduction steps: {REPO_URL}

Research use only. Example images are from public forensics test sets (CASIAv1, Columbia, COVERAGE); models
were trained on CASIAv2. Upstream model code: jmhppj/MAMQ-Net (MIT).
""", encoding="utf-8")
    n = sum(1 for _ in OUT.rglob("*") if _.is_file())
    mb = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 2**20
    print(f"built {OUT} ({n} files, {mb:.1f} MB): runs {', '.join(runs)}; gallery runs {', '.join(gal['runs'])}")


if __name__ == "__main__":
    main()
