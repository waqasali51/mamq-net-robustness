"""Build the report web page from the results: report/template.html -> report/site/index.html.

Usage (repo root): python scripts/build_report.py
Inputs: results/tables/*.md (scripts/make_figures.py), results/summary.csv, figures/*.png,
report/gallery/ (scripts/make_gallery.py). Placeholders in the template:
  {{table:NAME}}   results/tables/NAME.md as a caption + HTML table(s)
  {{figure:NAME|caption}}  figures/NAME.png
  {{bars}}         headline bars (summary.csv)
  {{gallery}}      gallery data (JSON)
  {{runs_done}}    the variants that have results
  {{KEY}}          a text block from report/content.html, written as "<!-- @KEY -->" followed by HTML
The page loads figures and gallery strips as its own files (report/site/figures, report/site/gallery).
"""
import html
import json
import re
import shutil
from pathlib import Path

import markdown
import pandas as pd

ROOT = Path.cwd()
SITE = ROOT / "report" / "site"
RUNS = ["A_baseline", "B_strongaug", "C0_pairedctrl", "C_consistency", "D_dqtfilm"]
NAMES = {"A_baseline": "A · paper's model", "B_strongaug": "B · degradation training",
         "C0_pairedctrl": "C0 · paired views", "C_consistency": "C · + consistency loss",
         "D_dqtfilm": "D · B + DQT-FiLM"}
COLORS = {"A_baseline": "#257de0", "B_strongaug": "#f47230", "C0_pairedctrl": "#00b894",
          "C_consistency": "#f2a600", "D_dqtfilm": "#ee7fac"}


def table(name):
    md = (ROOT / "results" / "tables" / f"{name}.md").read_text(encoding="utf-8").strip()
    parts = md.split("\n\n", 1)
    cap, body = (parts[0], parts[1]) if len(parts) == 2 and not parts[0].startswith("|") else ("", md)
    body_html = markdown.markdown(body, extensions=["tables"])
    body_html = re.sub(r"<table>", '<div class="scroll"><table>', body_html).replace("</table>", "</table></div>")
    return f'<figure class="tbl">{body_html}<figcaption>{markdown.markdown(cap)[3:-4]}</figcaption></figure>'


def query_table():
    """One table from the query diagnoses: does each model's query depend on the image?"""
    srcs = [("A", "query_diagnosis"), ("B", "query_diagnosis_B_strongaug"),
            ("First C (collapsed)", "query_diagnosis_C_emacentre_collapsed"), ("C (final)", "query_diagnosis_C_consistency")]
    srcs = [(n, f) for n, f in srcs if (ROOT / "results" / "tables" / f"{f}.csv").exists()]
    d = {n: pd.read_csv(ROOT / "results" / "tables" / f"{f}.csv") for n, f in srcs}
    head = "".join(f'<th colspan="3" style="text-align:center">{n}</th>' for n in d)
    sub = "".join('<th style="text-align:right">same image</th><th style="text-align:right">different</th>'
                  '<th style="text-align:right">image part</th>' for _ in d)
    rows = ""
    for i, lvl in enumerate(next(iter(d.values()))["level"]):
        cells = "".join(f'<td style="text-align:right">{t.iloc[i, 2]:.4f}</td><td style="text-align:right">{t.iloc[i, 3]:.4f}</td>'
                        f'<td style="text-align:right">{t["centred/raw norm"].iloc[i]:.3f}</td>' for t in d.values())
        rows += f"<tr><td>{lvl}</td>{cells}</tr>"
    return ('<figure class="tbl"><div class="scroll"><table><thead><tr><th></th>' + head + "</tr><tr><th>Level</th>"
            + sub + "</tr></thead><tbody>" + rows + "</tbody></table></div><figcaption>MFAM query embeddings on 16 "
            "CASIAv1 images. <i>Same image</i>: raw cosine between a clean and a heavily degraded view (×0.5 + JPEG "
            "QF50); <i>different</i>: raw cosine between clean views of different images; <i>image part</i>: norm of "
            "the queries after subtracting their mean over the images, relative to the raw norm. Raw cosines near 1 "
            "everywhere mean a shared component dominates; an image part near 0 means the queries ignore the image."
            "</figcaption></figure>")


def figure(arg):
    name, _, cap = arg.partition("|")
    shutil.copy(ROOT / "figures" / f"{name}.png", SITE / "figures" / f"{name}.png")
    return (f'<figure class="plate"><img src="figures/{name}.png" alt="{html.escape(cap)}" loading="lazy">'
            f'<figcaption>{cap}</figcaption></figure>')


def bars(df):
    rows = [("CASIAv1, clean", "casia1", "clean"), ("CASIAv1, social heavy (×0.5 + QF50)", "casia1", "social_heavy"),
            ("Columbia, clean", "columbia", "clean"), ("Columbia, JPEG QF50", "columbia", "jpeg50")]
    out = []
    for title, ds, cond in rows:
        items = []
        for r in RUNS:
            v = df[(df.run == r) & (df.dataset == ds) & (df.condition == cond)].f1
            if len(v):
                f = float(v.iloc[0])
                items.append(f'<div class="bar"><span class="lab">{NAMES[r]}</span><span class="track">'
                             f'<i style="width:{f * 100:.1f}%;background:{COLORS[r]}"></i></span>'
                             f'<b>{f:.3f}</b></div>')
        out.append(f'<div class="bars"><h4>{title}</h4>{"".join(items)}</div>')
    return '<div class="barset">' + "".join(out) + "</div>"


def static_gallery(g):
    """Print-only panels (one random image per test set, clean and heavy social chain); the screen shows the
    interactive gallery instead."""
    ds_name = {"casia1": "CASIAv1", "columbia": "Columbia", "coverage": "COVERAGE"}
    short = {r: r.split("_")[0] for r in g["runs"]}
    out = []
    for ds in g["datasets"]:
        i = g["picks"][ds][0]
        for cond, lab in (("clean", "clean"), ("social_heavy", "heavy social chain (×0.5 + JPEG 50)")):
            key = f"{ds}_{i:04d}_{cond}"
            it = next(x for x in g["items"] if x["key"] == key)
            f1 = " · ".join(f"{short[r]} {it['f1'][r]:.2f}" for r in g["runs"])
            out.append(f'<figure class="plate"><img src="gallery/{key}.jpg" alt="{ds_name[ds]} {lab}">'
                       f'<figcaption>{ds_name[ds]}, {html.escape(it["image"])}, {lab}. Left to right: input, ground '
                       f'truth, {", ".join(short[r] for r in g["runs"])}. F1: {f1}</figcaption></figure>')
    return '<div class="static">' + "".join(out) + "</div>"


def main():
    SITE.mkdir(parents=True, exist_ok=True)
    for child in SITE.iterdir():  # empty it in place (a local preview server may hold the folder open)
        shutil.rmtree(child) if child.is_dir() else child.unlink()
    (SITE / "figures").mkdir()
    shutil.copytree(ROOT / "report" / "gallery", SITE / "gallery")
    df = pd.read_csv(ROOT / "results" / "summary.csv")
    g = json.loads((ROOT / "report" / "gallery" / "gallery.json").read_text())
    g["names"], g["colors"] = {r: NAMES[r] for r in g["runs"]}, {r: COLORS[r] for r in g["runs"]}
    page = (ROOT / "report" / "template.html").read_text(encoding="utf-8")
    page = page.replace("{{bars}}", bars(df)).replace("{{query_table}}", query_table())
    page = page.replace("{{gallery}}", json.dumps(g).replace("</", "<\\/"))
    page = page.replace("{{static_gallery}}", static_gallery(g))
    page = page.replace("{{runs_done}}", ", ".join(r.split("_")[0] for r in RUNS if r in set(df.run)))
    content = (ROOT / "report" / "content.html").read_text(encoding="utf-8")
    for key, block in re.findall(r"<!-- @(\w+) -->\n(.*?)(?=\n<!-- @|\Z)", content, flags=re.S):
        page = page.replace("{{" + key + "}}", block.strip())
    page = re.sub(r"\{\{table:([\w]+)\}\}", lambda m: table(m.group(1)), page)
    page = re.sub(r"\{\{figure:([^}]+)\}\}", lambda m: figure(m.group(1)), page)
    left = re.findall(r"\{\{[^}]+\}\}", page)
    assert not left, f"unfilled placeholders: {left}"
    (SITE / "index.html").write_text(page, encoding="utf-8")
    n = sum(1 for _ in SITE.rglob("*") if _.is_file())
    print(f"wrote {SITE / 'index.html'} ({n} files, "
          f"{sum(p.stat().st_size for p in SITE.rglob('*') if p.is_file()) / 2**20:.1f} MB)")


if __name__ == "__main__":
    main()
