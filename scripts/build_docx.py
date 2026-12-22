"""Build the Word version of the report from the same sources as the web page.

Usage (repo root): python scripts/build_docx.py   -> report/MAMQ-Net_robustness_report.docx
Sources: report/content.html (text blocks), results/tables/*.md, figures/*.png, report/gallery/.
Section order and wording follow report/template.html; the interactive gallery becomes a static
page of panels (one random image per test set, heavy social chain).
"""
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path.cwd()
OUT = ROOT / "report" / "MAMQ-Net_robustness_report.docx"
FONT, INK, MUTE, ACCENT = "Calibri", RGBColor(0x1A, 0x18, 0x17), RGBColor(0x5B, 0x4F, 0x4B), RGBColor(0x99, 0x0F, 0x3D)
TEXT_W = Cm(16.5)


def blocks():
    content = (ROOT / "report" / "content.html").read_text(encoding="utf-8")
    return {k: v.strip() for k, v in re.findall(r"<!-- @(\w+) -->\n(.*?)(?=\n<!-- @|\Z)", content, flags=re.S)}


def template_text():
    """Fixed prose that lives in the template (setup and fairness sections)."""
    t = (ROOT / "report" / "template.html").read_text(encoding="utf-8")
    sec = lambda sid: re.search(rf'<section class="band" id="{sid}"><div class="wrap">(.*?)</div></section>', t, re.S).group(1)
    return sec


class Html2Docx(HTMLParser):
    """Writes the small HTML subset used in content blocks (p, ul/li, b/strong, i/em, code, table, figure)."""

    def __init__(self, doc):
        super().__init__()
        self.doc, self.p, self.fmt, self.list = doc, None, [], False
        self.table, self.row, self.cell, self.skip = None, None, None, 0

    def para(self, style=None):
        self.p = self.doc.add_paragraph(style=style)
        return self.p

    def handle_starttag(self, tag, attrs):
        if tag in ("h1", "h2", "h3", "h4", "nav", "script", "button"):
            self.skip += 1
        elif tag == "p":
            self.para()
        elif tag == "li":
            self.para("List Bullet")
        elif tag in ("b", "strong"):
            self.fmt.append("b")
        elif tag in ("i", "em"):
            self.fmt.append("i")
        elif tag == "code":
            self.fmt.append("c")
        elif tag == "table":
            self.table = []
        elif tag == "tr" and self.table is not None:
            self.row = []
            self.table.append(self.row)
        elif tag in ("td", "th") and self.row is not None:
            self.cell = {"text": "", "head": tag == "th"}
            self.row.append(self.cell)
        elif tag == "figcaption":
            self.para().style = self.doc.styles["Caption"]

    def handle_endtag(self, tag):
        if tag in ("h1", "h2", "h3", "h4", "nav", "script", "button"):
            self.skip -= 1
        elif tag in ("b", "strong", "i", "em", "code") and self.fmt:
            self.fmt.pop()
        elif tag in ("td", "th"):
            self.cell = None
        elif tag == "table":
            add_table(self.doc, [[c["text"] for c in r] for r in self.table])
            self.table, self.row = None, None
        elif tag in ("p", "li", "figcaption"):
            self.p = None

    def handle_data(self, data):
        if self.skip:
            return
        if self.cell is not None:
            self.cell["text"] += data
            return
        if not data.strip() and self.p is None:
            return
        if self.p is None:
            self.para()
        r = self.p.add_run(re.sub(r"\s+", " ", data))
        r.bold, r.italic = "b" in self.fmt or None, "i" in self.fmt or None
        if "c" in self.fmt:
            r.font.name = "Consolas"
            r.font.size = Pt(9.5)


def shade(cell, hex_fill):
    tc = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hex_fill)
    tc.append(sh)


def add_table(doc, rows, bold_cells=None, font=8.5):
    rows = [r for r in rows if r]
    n = max(len(r) for r in rows)
    if n > 8:  # wide tables: short dataset names in the header (explained in the caption)
        rows[0] = [h.replace("CASIAv1", "CAS").replace("Columbia", "COL").replace("COVERAGE", "COV") for h in rows[0]]
    t = doc.add_table(rows=len(rows), cols=n)
    t.style = doc.styles["Table Grid"]
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    # first column sized to its text, the rest share the remaining width
    clean = lambda x: x.replace("**", "").strip()
    first = max(len(clean(r[0])) for r in rows)
    w0 = min(max(first * 0.17, 2.2), 5.5 if n > 4 else 7.5)
    widths = [Cm(w0)] + [Cm((16.5 - w0) / (n - 1))] * (n - 1) if n > 1 else [TEXT_W]
    for i, r in enumerate(rows):
        for j in range(n):
            txt = r[j] if j < len(r) else ""
            c = t.cell(i, j)
            c.width = widths[j]
            c.text = ""
            p = c.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            strong = "**" in txt
            run = p.add_run(clean(txt))
            run.font.size = Pt(font)
            run.bold = (i == 0) or strong or bool(bold_cells and (i, j) in bold_cells)
            if strong and i > 0 and j > 0:
                run.font.color.rgb = ACCENT
            if j > 0 and i > 0 and re.match(r"^[−+\-]?\d", clean(txt)):
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            if i == 0:
                shade(c, "F3E1DB")
        if i == 0:  # repeat the header row on every page the table spans
            trpr = t.rows[0]._tr.get_or_add_trPr()
            h = OxmlElement("w:tblHeader"); h.set(qn("w:val"), "true"); trpr.append(h)
    for j, col in enumerate(t.columns):
        col.width = widths[j]
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def md_table(doc, name):
    """results/tables/NAME.md: caption paragraph, then one or more pipe tables (bold dataset labels between)."""
    md = (ROOT / "results" / "tables" / f"{name}.md").read_text(encoding="utf-8").strip()
    parts = md.split("\n\n")
    caption = parts[0] if not parts[0].startswith("|") else ""
    for chunk in parts[1:] if caption else parts:
        lines = [l for l in chunk.splitlines() if l.strip()]
        if lines and lines[0].startswith("**") and not lines[0].startswith("|"):
            p = doc.add_paragraph(); r = p.add_run(lines[0].strip("*")); r.bold = True
            p.paragraph_format.keep_with_next = True
            lines = lines[1:]
        rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines
                if l.startswith("|") and not re.fullmatch(r"\|[\s:\-|]+\|", l.strip())]
        if rows:
            add_table(doc, rows, font=7 if len(rows[0]) > 10 else 7.5 if len(rows[0]) > 6 else 8.5)
    if caption:
        cap = doc.add_paragraph(style="Caption")
        wide = any(l.count("|") > 9 for l in md.splitlines())
        cap.add_run(re.sub(r"\*\*", "", caption) + (" CAS = CASIAv1, COL = Columbia, COV = COVERAGE." if wide else ""))


def figure(doc, name, caption, width=TEXT_W):
    doc.add_picture(str(ROOT / "figures" / f"{name}.png"), width=width)
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph(caption, style="Caption")


def heading(doc, text, level):
    h = doc.add_heading(text, level=level)
    return h


def styles(doc):
    st = doc.styles
    st["Normal"].font.name, st["Normal"].font.size, st["Normal"].font.color.rgb = FONT, Pt(10.5), INK
    st["Normal"].paragraph_format.space_after = Pt(6)
    st["Normal"].paragraph_format.line_spacing = 1.15
    for name, size, before in (("Title", 24, 0), ("Heading 1", 15, 18), ("Heading 2", 12, 12)):
        s = st[name]
        s.font.name, s.font.size, s.font.bold, s.font.color.rgb = FONT, Pt(size), True, INK
        s.paragraph_format.space_before, s.paragraph_format.space_after = Pt(before), Pt(6)
        s.paragraph_format.keep_with_next = True
        rpr = s.element.get_or_add_rPr()
        fonts = rpr.find(qn("w:rFonts"))
        if fonts is None:
            fonts = OxmlElement("w:rFonts")
            rpr.append(fonts)
        for a in ("w:ascii", "w:hAnsi", "w:cs"):
            fonts.set(qn(a), FONT)
    cap = st["Caption"]
    cap.font.name, cap.font.size, cap.font.italic, cap.font.bold, cap.font.color.rgb = FONT, Pt(8.5), False, False, MUTE
    cap.paragraph_format.space_after = Pt(10)


def gallery(doc):
    g = json.loads((ROOT / "report" / "gallery" / "gallery.json").read_text())
    names = {"A_baseline": "A", "B_strongaug": "B", "C0_pairedctrl": "C0", "C_consistency": "C", "D_dqtfilm": "D"}
    ds_name = {"casia1": "CASIAv1", "columbia": "Columbia", "coverage": "COVERAGE"}
    for ds in g["datasets"]:
        i = g["picks"][ds][0]
        for cond in ("clean", "social_heavy"):
            key = f"{ds}_{i:04d}_{cond}"
            it = next(x for x in g["items"] if x["key"] == key)
            p = doc.add_paragraph(); r = p.add_run(f"{ds_name[ds]}, image {it['image']} — "
                                                     f"{'clean' if cond == 'clean' else 'heavy social chain (×0.5 + JPEG 50)'}")
            r.bold, r.font.size = True, Pt(9)
            p.paragraph_format.keep_with_next = True
            doc.add_picture(str(ROOT / "report" / "gallery" / f"{key}.jpg"), width=TEXT_W)
            doc.paragraphs[-1].paragraph_format.keep_with_next = True
            cap = doc.add_paragraph(style="Caption")
            cap.add_run("Left to right: input, ground truth, " + ", ".join(names[x] for x in g["runs"]) + ".  F1: "
                        + " · ".join(f"{names[x]} {it['f1'][x]:.2f}" for x in g["runs"]))


def main():
    b, sec = blocks(), template_text()
    doc = Document()
    s = doc.sections[0]
    s.page_height, s.page_width = Cm(29.7), Cm(21.0)
    s.left_margin = s.right_margin = Cm(2.2)
    s.top_margin = s.bottom_margin = Cm(2.0)
    styles(doc)

    doc.add_paragraph(re.sub("<[^>]+>", "", b["headline"]), style="Title")
    Html2Docx(doc).feed(f"<p>{b['lede']}</p>")
    meta = doc.add_paragraph()
    df = pd.read_csv(ROOT / "results" / "summary.csv")
    runs_done = ", ".join(r.split("_")[0] for r in ["A_baseline", "B_strongaug", "C0_pairedctrl", "C_consistency",
                                                      "D_dqtfilm"] if r in set(df.run))
    m = meta.add_run("Reproduction and ablation of MAMQ-Net (NeurIPS 2026). Trained on CASIAv2 (5k images), 15 epochs, "
                     f"one RTX 5080, one seed. Variants with results: {runs_done}.")
    m.font.size, m.font.color.rgb = Pt(9), MUTE
    Html2Docx(doc).feed(b["status"])

    heading(doc, "What we found", 1)
    for title, text in re.findall(r"<div[^>]*><b>(.*?)</b><span>(.*?)</span></div>", b["findings"], re.S):
        p = doc.add_paragraph(style="List Bullet")
        r = p.add_run(re.sub("<[^>]+>", "", title) + " "); r.bold = True
        p.add_run(re.sub("<[^>]+>", "", text))

    setup = sec("setup")
    heading(doc, re.search(r"<h2>(.*?)</h2>", setup).group(1), 1)
    Html2Docx(doc).feed(re.search(r"</h2>\s*(<p>.*?</p>)", setup, re.S).group(1))
    figure(doc, "fig0_pipeline", "Figure 1. The study end to end. (a) Five variants trained on the same data, one "
                                 "change at a time. (b) The authors' MAMQ-Net with DQT-FiLM (D, pink) on the noise branch "
                                 "and the query consistency loss (C, yellow) on the queries of a clean and a heavily "
                                 "degraded view. (c) The evaluation and the comparisons fixed in advance.")
    Html2Docx(doc).feed(b["variants"])
    figure(doc, "fig1_degradations", "Figure 2. The test attacks (authors' code) and the two social-media chains we "
                                     "added, on one CASIAv1 image; insets enlarge the tampered region.")

    fair = sec("fair")
    heading(doc, re.search(r"<h2>(.*?)</h2>", fair).group(1), 1)
    Html2Docx(doc).feed(fair.split("</h2>", 1)[1])

    heading(doc, re.sub("<[^>]+>", "", b["results_head"]), 1)
    heading(doc, "Table 1 · Clean images, against the paper and same-data baselines", 2)
    md_table(doc, "T1_clean_vs_paper")
    heading(doc, "Table 2 · Attacks, as in the paper's Tables 11–12", 2)
    md_table(doc, "T2_attacks_vs_paper")
    figure(doc, "fig3_robustness_curves", "Figure 3. F1 against attack strength. Grey diamonds: the paper's full-scale "
                                          "model where it reports more than one level.")
    figure(doc, "fig4_retention_vs_paper", "Figure 4. Retention (attacked / clean F1) against the paper. Scale is left "
                                           "out because the procedures differ.")
    heading(doc, "Table 3 · Rescaling (not comparable with the paper)", 2)
    md_table(doc, "T3_scale_vs_paper")
    heading(doc, "Table 4 · One change at a time", 2)
    md_table(doc, "T5_one_change_at_a_time")
    heading(doc, "Table 5 · Each variant against A, per image, with 95% intervals", 2)
    md_table(doc, "T4_variants_vs_A")
    figure(doc, "fig5_gain_vs_baseline", "Figure 5. Change in F1 relative to A with 95% bootstrap intervals over test "
                                         "images. Shaded rows: the social-media chains.")
    figure(doc, "fig2_training_curves", "Figure 6. Training loss and the monitoring curves on CASIAv1 (never used to "
                                        "pick a checkpoint; the final epoch is always reported).")

    heading(doc, re.sub("<[^>]+>", "", b["loss_head"]), 1)
    Html2Docx(doc).feed(b["loss_text"])
    from build_report import query_table  # same table as the web page
    Html2Docx(doc).feed(query_table())
    Html2Docx(doc).feed(b["loss_final"])

    heading(doc, re.sub("<[^>]+>", "", b["film_head"]), 1)
    Html2Docx(doc).feed(b["film_text"])
    md_table(doc, "film_diagnosis")

    heading(doc, "Side by side on test images drawn at random", 1)
    doc.add_paragraph("Images were sampled with a fixed seed, not chosen by result. Magenta marks the predicted "
                      "tampered region (probability above 0.5); the numbers are each model's F1 on that image. "
                      "The web report shows 12 images under five attacks; the interactive page shows 30 under seven.")
    gallery(doc)

    heading(doc, "Explore the results interactively", 1)
    Html2Docx(doc).feed(b["demo"])
    heading(doc, "What these results do not show", 1)
    Html2Docx(doc).feed(b["limits"])
    heading(doc, "Reproduce everything", 1)
    doc.add_paragraph("Every number and figure is regenerated from the repository; each run stores a frozen copy of "
                      "its code and the git commit it came from.")
    for line in re.sub("<[^>]+>", "", b["repro"]).splitlines():
        p = doc.add_paragraph()
        r = p.add_run(line); r.font.name, r.font.size = "Consolas", Pt(8.5)
        p.paragraph_format.space_after = Pt(0)
    doc.add_paragraph()
    f = doc.add_paragraph(re.sub("<[^>]+>", "", b["footer"]))
    f.runs[0].font.size, f.runs[0].font.color.rgb = Pt(9), MUTE
    doc.core_properties.title = re.sub("<[^>]+>", "", b["headline"])
    doc.core_properties.subject = "MAMQ-Net reproduction and robustness study"
    doc.save(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    main()
