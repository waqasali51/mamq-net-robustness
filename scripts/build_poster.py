"""Build the A0 poster: report/poster/template.html -> build/poster/index.html.

Usage (repo root): python scripts/build_poster.py
Then print it:    python scripts/build_pdf.py --site build/poster --out report/MAMQ-Net_poster.pdf
Inputs: results/summary.csv, results/reference_protocol_mvss.csv, results/paper_reference.csv, figures/*.svg,
report/gallery/ (scripts/make_gallery.py), report/paper/meta.json (links shared with the report).
Placeholders: {{fig:NAME}}, {{bars:KIND}}, {{strips}}, {{qr:KEY}}, {{meta:KEY}}.
"""
import io
import json
import re
import shutil
import sys
from pathlib import Path

import pandas as pd
import qrcode
import qrcode.image.svg

sys.path.insert(0, str(Path.cwd() / "scripts"))

ROOT = Path.cwd()
OUT = ROOT / "build" / "poster"
RUNS = ["A_baseline", "B_strongaug", "C0_pairedctrl", "C_consistency", "D_dqtfilm"]
SHORT = {"A_baseline": "A", "B_strongaug": "B", "C0_pairedctrl": "C0", "C_consistency": "C", "D_dqtfilm": "D"}
NAME = {"A_baseline": "paper's model", "B_strongaug": "+ degradation aug.", "C0_pairedctrl": "+ paired heavy view",
        "C_consistency": "+ consistency loss", "D_dqtfilm": "B + DQT-FiLM"}
COLOR = {"A_baseline": "#257de0", "B_strongaug": "#f47230", "C0_pairedctrl": "#00b894",
         "C_consistency": "#f2a600", "D_dqtfilm": "#ee7fac"}
STRIPS = [("casia1_0628_social_heavy", "CASIAv1 example 1: A and D lose the region, B, C0 and C keep it"),
          ("casia1_0573_social_heavy", "CASIAv1 example 2: all find it, A least well"),
          ("casia1_0825_social_heavy", "CASIAv1 example 3: every model fails, clean or degraded"),
          ("coverage_0079_social_heavy", "COVERAGE example: only part of the copied region is found, best by C0")]


def fig(name):
    src = ROOT / "figures" / f"{name}.svg"
    shutil.copy(src, OUT / "figures" / src.name)
    return f'<img src="figures/{src.name}" alt="{name}">'


def bar_rows(items, vmax):
    """items: (label, sublabel, value, colour, is_reference)."""
    out = []
    for lab, sub, v, col, ref in items:
        out.append(f'<div class="bar{" ref" if ref else ""}"><span class="lab"><b>{lab}</b>{sub}</span>'
                   f'<span class="track"><i style="width:{100 * v / vmax:.1f}%;background:{col}"></i></span>'
                   f'<span class="val">{v:.3f}</span></div>')
    return '<div class="bars">' + "".join(out) + "</div>"


def bars(kind):
    s = pd.read_csv(ROOT / "results" / "summary.csv")
    f1 = lambda r, d, c: float(s[(s.run == r) & (s.dataset == d) & (s.condition == c)].f1.iloc[0])  # noqa: E731
    if kind == "heavy":  # CASIAv1 under the heaviest chain
        return bar_rows([(SHORT[r], NAME[r], f1(r, "casia1", "social_heavy"), COLOR[r], False) for r in RUNS], 0.5)
    if kind == "clean":  # reproduction against the paper and same-data published models
        mv = pd.read_csv(ROOT / "results" / "reference_protocol_mvss.csv", comment="#").set_index("model")
        pr = pd.read_csv(ROOT / "results" / "paper_reference.csv")
        paper = float(pr[(pr.dataset == "casia1") & (pr.condition == "clean") & (pr.metric == "f1")].value.iloc[0])
        return bar_rows([
            ("Paper", "826k images, 150 epochs", paper, "#9a9a9a", True),
            ("A", "ours: 5k images, 15 epochs", f1("A_baseline", "casia1", "clean"), COLOR["A_baseline"], False),
            ("TruFor", "5k images, 150 epochs", float(mv.loc["TruFor", "casia1"]), "#c4c4c4", True),
            ("IML-ViT", "5k images, 200 epochs", float(mv.loc["IML-ViT", "casia1"]), "#c4c4c4", True),
            ("CAT-Net", "5k images, 200 epochs", float(mv.loc["CAT-Net", "casia1"]), "#c4c4c4", True)], 1.0)
    raise KeyError(kind)


def retention():
    t = pd.read_csv(ROOT / "results" / "tables" / "T2_attacks_vs_paper.csv")
    fams = [("jpeg", "JPEG"), ("blur", "Blur"), ("noise", "Noise")]
    models = [("paper", "Paper, full scale", "#9a9a9a"), ("A_baseline", "A&ensp;paper's recipe", COLOR["A_baseline"]),
              ("B_strongaug", "B&ensp;+ degradation aug.", COLOR["B_strongaug"]),
              ("C0_pairedctrl", "C0&ensp;+ paired heavy view", COLOR["C0_pairedctrl"])]
    head = "".join(f"<th>{n}</th>" for _, n in fams)
    rows = []
    for m, lab, col in models:
        cells = "".join(f"<td>{t[(t.dataset == 'casia1') & (t.family == f) & (t.model == m)].retention.iloc[0]:.2f}</td>"
                        for f, _ in fams)
        rows.append(f'<tr><td><span class="sw" style="background:{col}"></span>{lab}</td>{cells}</tr>')
    return f'<table class="pt"><thead><tr><th>CASIAv1 retention</th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


def main_table():
    import build_paper_report as rep
    html = rep.main_table("")
    html = re.sub(r"<figcaption>.*?</figcaption>", "", html, flags=re.S)
    return html.replace('class="main"', 'class="pt main"')


def strips():
    g = json.loads((ROOT / "report" / "gallery" / "gallery.json").read_text())
    items = {it["key"]: it for it in g["items"]}
    head = "".join(f"<span>{t}</span>" for t in ["Input", "Truth"] + [SHORT[r] for r in g["runs"]])
    rows = [f'<div class="strip-head">{head}</div>']
    for key, cap in STRIPS:
        shutil.copy(ROOT / "report" / "gallery" / f"{key}.jpg", OUT / "gallery" / f"{key}.jpg")
        f1 = items[key]["f1"]
        best = max(f1.values())
        nums = "<span></span><span></span>" + "".join(
            f'<span class="{"best" if f1[r] == best and best > 0 else ""}">{f1[r]:.2f}</span>' for r in g["runs"])
        rows.append(f'<figure class="strip"><img src="gallery/{key}.jpg" alt="{cap}"><div class="f1">{nums}</div>'
                    f"<figcaption>{cap}</figcaption></figure>")
    return "".join(rows)


def qr(url):
    img = qrcode.make("https://" + url, image_factory=qrcode.image.svg.SvgPathImage, box_size=10, border=1)
    buf = io.BytesIO()
    img.save(buf)
    svg = buf.getvalue().decode()
    return svg[svg.index("<svg"):]


def copy_fonts(out):
    """Write fonts/fonts.css with the self-hosted fonts inlined as data URIs: headless print can fire before
    separately fetched font files arrive, so inlining is what guarantees the PDF uses them."""
    import base64
    src = ROOT / "report" / "fonts"
    (out / "fonts").mkdir()
    css = (src / "fonts.css").read_text(encoding="utf-8")
    for f in src.glob("*.woff2"):
        css = css.replace(f"url({f.name})", "url(data:font/woff2;base64," + base64.b64encode(f.read_bytes()).decode() + ")")
    (out / "fonts" / "fonts.css").write_text(css, encoding="utf-8")
    for f in src.glob("OFL*.txt"):
        shutil.copy(f, out / "fonts" / f.name)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for child in OUT.iterdir():
        shutil.rmtree(child) if child.is_dir() else child.unlink()
    (OUT / "figures").mkdir()
    copy_fonts(OUT)
    shutil.copytree(ROOT / "report" / "assets", OUT / "assets")
    (OUT / "gallery").mkdir()
    meta = json.loads((ROOT / "report" / "paper" / "meta.json").read_text(encoding="utf-8"))
    page = (ROOT / "report" / "poster" / "template.html").read_text(encoding="utf-8")
    page = re.sub(r"\{\{meta:(\w+)\}\}", lambda m: meta.get(m.group(1), ""), page)
    page = re.sub(r"\{\{qr:(\w+)\}\}", lambda m: qr(meta[m.group(1)]), page)
    page = re.sub(r"\{\{fig:(\w+)\}\}", lambda m: fig(m.group(1)), page)
    page = re.sub(r"\{\{bars:(\w+)\}\}", lambda m: bars(m.group(1)), page)
    page = page.replace("{{strips}}", strips()).replace("{{retention}}", retention())
    page = page.replace("{{main_table}}", main_table())
    left = re.findall(r"\{\{[^}]+\}\}", page)
    assert not left, f"unfilled placeholders: {left}"
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print(f"wrote {OUT / 'index.html'}")


if __name__ == "__main__":
    main()
