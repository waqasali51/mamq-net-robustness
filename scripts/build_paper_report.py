"""Build the printable project report: report/paper/template.html -> build/paper_report/index.html.

Usage (repo root): python scripts/build_paper_report.py
Then print it:    python scripts/build_pdf.py --site build/paper_report --out report/MAMQ-Net_project_report.pdf

This is the A4 submission report (paper, method, modifications, recomputed results, findings). The web report
(scripts/build_report.py) is the interactive companion; both read the same result tables and figures.
Placeholders in the template:
  {{fig:N|NAME|caption|width%}}  figures/NAME.svg (vector) with "Figure N." caption
  {{tab:N|NAME}}                 results/tables/NAME.md with "Table N." caption
  {{tab:N|NAME|K}}               only the K-th table of that file (1-based), with the caption written above it
  {{main_table:N}}               F1 of every variant on clean, the paper's 18 attacks and the heaviest chain
  {{query_table:N}}              query diagnoses of A, B, the collapsed C and the final C
  {{meta:KEY}}                   report/paper/meta.json (author line, date, links)
"""
import json
import re
import shutil
import sys
from pathlib import Path

import markdown
import pandas as pd

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "scripts"))
import build_report as web  # noqa: E402  (shared table and query-table renderers)

OUT = ROOT / "build" / "paper_report"
RUNS = ["A_baseline", "B_strongaug", "C0_pairedctrl", "C_consistency", "D_dqtfilm"]
LABEL = {"A_baseline": "A&ensp;paper's model", "B_strongaug": "B&ensp;+ degradation aug.",
         "C0_pairedctrl": "C0&ensp;+ paired heavy view", "C_consistency": "C&ensp;+ consistency loss",
         "D_dqtfilm": "D&ensp;B + DQT-FiLM"}
DS = [("casia1", "CASIAv1"), ("columbia", "Columbia"), ("coverage", "COVERAGE")]


def fig(arg):
    num, name, cap, width = (arg.split("|") + ["100"])[:4]
    src = ROOT / "figures" / f"{name}.svg"
    if not src.exists():
        src = src.with_suffix(".png")
    shutil.copy(src, OUT / "figures" / src.name)
    return (f'<figure class="fig" style="--w:{width}%"><img src="figures/{src.name}" alt="Figure {num}">'
            f'<figcaption><b>Figure {num}.</b> {cap}</figcaption></figure>')


def tab(arg):
    num, name, *part = arg.split("|")
    if not part:
        return web.table(name).replace("<figcaption>", f"<figcaption><b>Table {num}.</b> ", 1)
    # files with several tables: each is "caption paragraph, blank line, table"
    md = (ROOT / "results" / "tables" / f"{name}.md").read_text(encoding="utf-8").replace("\r\n", "\n").strip()
    paras = md.split("\n\n")
    pairs = [(paras[i], paras[i + 1]) for i in range(len(paras) - 1)
             if not paras[i].startswith("|") and paras[i + 1].startswith("|")]
    cap, body = pairs[int(part[0]) - 1]
    body_html = markdown.markdown(body, extensions=["tables"])
    return (f'<figure class="tbl"><div class="scroll">{body_html}</div><figcaption><b>Table {num}.</b> '
            f"{markdown.markdown(cap)[3:-4]}</figcaption></figure>")


def main_table(num):
    s = pd.read_csv(ROOT / "results" / "summary.csv")
    ref = pd.read_csv(ROOT / "results" / "paper_reference.csv")
    attacks = [c for c in s.condition.unique() if c.startswith(("jpeg", "blur", "noise"))]
    assert len(attacks) == 18, attacks
    cols = [("clean", "Clean"), ("att", "Attacks"), ("social_heavy", "Heavy")]
    val = {}
    for r in RUNS:
        for d, _ in DS:
            q = s[(s.run == r) & (s.dataset == d)].set_index("condition").f1
            val[r, d] = {"clean": q["clean"], "att": q[attacks].mean(), "social_heavy": q["social_heavy"]}
    paper = {}
    for d, _ in DS:
        p = ref[(ref.dataset == d) & (ref.metric == "f1")].set_index("condition").value
        paper[d] = {"clean": p["clean"], "att": p[["jpeg_avg", "blur_avg", "noise_avg"]].mean(), "social_heavy": None}
    best = {(d, c): max(val[r, d][c] for r in RUNS) for d, _ in DS for c, _ in cols}
    head1 = "".join(f'<th colspan="3" class="grp">{n}</th>' for _, n in DS)
    head2 = "".join(f"<th>{n}</th>" for _ in DS for _, n in cols)
    rows = ['<tr class="ref"><td>Paper (826k img., 150 ep.)</td>' + "".join(
        f"<td>{paper[d][c]:.3f}</td>" if paper[d][c] is not None else "<td>–</td>" for d, _ in DS for c, _ in cols)
        + "</tr>"]
    for r in RUNS:
        cells = "".join(
            f"<td{' class=b' if abs(val[r, d][c] - best[d, c]) < 5e-4 else ''}>{val[r, d][c]:.3f}</td>"
            for d, _ in DS for c, _ in cols)
        rows.append(f"<tr><td>{LABEL[r]}</td>{cells}</tr>")
    return (f'<figure class="tbl"><div class="scroll"><table class="main"><thead><tr><th rowspan="2">Model</th>{head1}'
            f"</tr><tr>{head2}</tr></thead><tbody>{''.join(rows)}</tbody></table></div><figcaption><b>Table {num}.</b> "
            "Pixel-F1 of every variant (mean over test images, threshold 0.5). <i>Attacks</i>: mean over the "
            "paper's robustness grid (JPEG QF 100–50, blur kernel 3–23, noise variance 3–23; for the paper, the mean "
            "of its three per-family averages in Tables 11–12). <i>Heavy</i>: our heaviest social-media chain "
            "(halve, JPEG quality 50, restore size), not part of the paper's protocol. Bold: best of our variants. "
            "Our variants train on 5k images for 15 epochs, so the paper row is a reference, not a target."
            "</figcaption></figure>")


def query_table(num):
    return web.query_table().replace("<figcaption>", f"<figcaption><b>Table {num}.</b> ", 1)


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
    web.SITE = OUT  # web.table/query_table write nothing, but keep paths consistent
    meta = json.loads((ROOT / "report" / "paper" / "meta.json").read_text(encoding="utf-8"))
    page = (ROOT / "report" / "paper" / "template.html").read_text(encoding="utf-8")
    page = re.sub(r"\{\{meta:(\w+)\}\}", lambda m: meta.get(m.group(1), ""), page)
    page = re.sub(r"\{\{main_table:(\w+)\}\}", lambda m: main_table(m.group(1)), page)
    page = re.sub(r"\{\{query_table:(\w+)\}\}", lambda m: query_table(m.group(1)), page)
    page = re.sub(r"\{\{fig:([^}]+)\}\}", lambda m: fig(m.group(1)), page)
    page = re.sub(r"\{\{tab:([^}]+)\}\}", lambda m: tab(m.group(1)), page)
    left = re.findall(r"\{\{[^}]+\}\}", page)
    assert not left, f"unfilled placeholders: {left}"
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print(f"wrote {OUT / 'index.html'}")


if __name__ == "__main__":
    markdown  # imported by build_report; listed here so the dependency is explicit
    main()
