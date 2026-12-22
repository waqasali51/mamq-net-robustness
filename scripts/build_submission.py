"""Assemble the course submission: build/submission/ (and a copy of each file under --copy-to, if given).

Usage (repo root, after the report and poster PDFs are built):
  python scripts/build_submission.py [--paper paper/MAMQ-Net_NeurIPS2026.pdf] [--copy-to DIR]

Produces
  1_Report_MAMQ-Net_robustness.pdf       the project report (scripts/build_paper_report.py + build_pdf.py)
  2_Poster_MAMQ-Net_robustness.pdf       the A0 poster (scripts/build_poster.py + build_pdf.py), plus a PNG preview
  3_Paper_MAMQ-Net_NeurIPS2026.pdf       the implemented paper (not in git: not ours to redistribute)
  4_Implementation_evidence.zip          code at HEAD, per-run configs and logs, results, figures, EVIDENCE.md
  README.txt                             what each file is and where the live material is
The evidence archive leaves out data, pretrained weights and checkpoints (12 GB); EVIDENCE.md lists every
final checkpoint with its size and SHA-256 so they can be matched on request.
"""
import argparse
import hashlib
import io
import json
import shutil
import subprocess
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path.cwd()
OUT = ROOT / "build" / "submission"
RUNS = ["A_baseline", "B_strongaug", "C0_pairedctrl", "C_consistency", "D_dqtfilm"]
EXTRA_RUNS = {"_C_consistency_rawcos_aborted": "first C: raw-cosine loss, degenerate, aborted after 2 epochs",
              "_C_consistency_emacentre_collapsed": "second C: running-mean centring, queries collapsed"}
RUN_FILES = ["config.json", "train_log.csv", "eval_curve.csv", "DONE"]


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def sha256(path, block=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def run_table():
    rows = []
    for r in RUNS + list(EXTRA_RUNS):
        d = ROOT / "runs" / r
        log = pd.read_csv(d / "train_log.csv")
        ck = d / "model_final.pt"
        rows.append({"run": r, "epochs": len(log), "train_min": round(log.sec.sum() / 60),
                     "img_per_s": round(log.img_per_s.mean(), 1), "final_loss": round(log.loss.iloc[-1], 4),
                     "checkpoint": ck.name if ck.exists() else "–",
                     "size_MB": round(ck.stat().st_size / 2**20) if ck.exists() else "–",
                     "sha256": sha256(ck) if ck.exists() else "–"})
    return pd.DataFrame(rows)


def evidence_md(commit, runs):
    ev = ROOT / "build" / "evidence"
    gpu = (ev / "gpu.txt").read_text(encoding="utf-8", errors="replace").strip() if (ev / "gpu.txt").exists() else "n/a"
    test = (ev / "test_protocol.txt").read_text(encoding="utf-8", errors="replace").strip() if (ev / "test_protocol.txt").exists() else "not run"
    test = "\n".join(line for line in test.splitlines() if "Warning" not in line and "warnings.warn" not in line)
    s = pd.read_csv(ROOT / "results" / "summary.csv")
    md = [f"# Implementation evidence: MAMQ-Net robustness study",
          "",
          f"Code commit: `{commit}` (github.com/waqasali51/mamq-net-robustness). Archive built {datetime.now():%Y-%m-%d %H:%M}.",
          "",
          "## What is in this archive",
          "",
          "| Folder | Contents |",
          "|---|---|",
          "| `code/` | the repository at the commit above (`git archive`): study code `mamqx/`, configs, tests, scripts, the upstream model vendored unmodified in `third_party/`, report and poster sources |",
          "| `runs/<variant>/` | each training run's resolved config, per-epoch training log (`train_log.csv`: loss terms, learning rate, seconds, images/s) and monitoring curve (`eval_curve.csv`) |",
          "| `logs/` | the training queue logs and the evaluation logs of every variant |",
          "| `results/` | `summary.csv` (mean F1/IoU/AUC per variant, test set and condition), `per_image/` (every test image under every condition), `tables/` (every table in the report) |",
          "| `figures/` | every figure in the report and poster (PNG and SVG) |",
          "| `evidence/` | hardware and software versions, and the output of the protocol parity test |",
          "",
          "Not included: the datasets (their own licences), pretrained weights (MiT-B3, NoisePrint++) and the 12 GB of checkpoints. The final checkpoints are listed below with their SHA-256 so they can be matched on request.",
          "",
          "## Runs",
          "",
          "| Run | Epochs | Train time (min) | Images/s | Final loss | Checkpoint | Size (MB) | SHA-256 |",
          "|---|---:|---:|---:|---:|---|---:|---|"]
    for _, r in runs.iterrows():
        note = f" ({EXTRA_RUNS[r.run]})" if r.run in EXTRA_RUNS else ""
        md.append(f"| {r.run}{note} | {r.epochs} | {r.train_min} | {r.img_per_s} | {r.final_loss} | {r.checkpoint} | {r.size_MB} | `{r.sha256}` |")
    md += ["",
           f"Evaluation: {s.run.nunique()} variants × {s.dataset.nunique()} test sets × {s.condition.nunique()} conditions = {len(s)} rows in `results/summary.csv`; "
           f"per-image rows in `results/per_image/`.",
           "",
           "## Hardware and software",
           "",
           "```", gpu, "```",
           "",
           "## Protocol parity test (`python tests/test_protocol.py`)",
           "",
           "Checks that our pre-processing, attacks and metrics reproduce IMDL-BenCo's own outputs exactly.",
           "",
           "```", test, "```",
           "",
           "## How to check a number",
           "",
           "Every table and figure is regenerated from `results/per_image/` by `code/scripts/make_figures.py`; the report by",
           "`code/scripts/build_paper_report.py`. To recompute the results themselves, follow `code/README.md` (environment, data,",
           "training queue, evaluation)."]
    return "\n".join(md) + "\n"


def add_tree(z, src, arc, pattern="*"):
    for p in sorted(src.rglob(pattern)):
        if p.is_file() and "__pycache__" not in p.parts:
            z.write(p, f"{arc}/{p.relative_to(src).as_posix()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", type=Path, default=ROOT / "paper" / "MAMQ-Net_NeurIPS2026.pdf")
    ap.add_argument("--copy-to", type=Path, default=None)
    a = ap.parse_args()
    report, poster = ROOT / "report" / "MAMQ-Net_project_report.pdf", ROOT / "report" / "MAMQ-Net_poster.pdf"
    for f in (report, poster, a.paper):
        assert f.exists(), f"missing {f}: build it first (see the module docstring)"
    if git("status", "--porcelain"):
        print("warning: uncommitted changes; the archive's code/ is HEAD, not the working tree")
    commit = git("rev-parse", "HEAD")

    OUT.mkdir(parents=True, exist_ok=True)
    for child in OUT.iterdir():
        shutil.rmtree(child) if child.is_dir() else child.unlink()
    shutil.copy(report, OUT / "1_Report_MAMQ-Net_robustness.pdf")
    shutil.copy(poster, OUT / "2_Poster_MAMQ-Net_robustness.pdf")
    import pymupdf  # poster preview for quick viewing
    pymupdf.open(poster)[0].get_pixmap(dpi=60).save(OUT / "2_Poster_MAMQ-Net_robustness_preview.png")
    shutil.copy(a.paper, OUT / "3_Paper_MAMQ-Net_NeurIPS2026.pdf")

    runs = run_table()
    with zipfile.ZipFile(OUT / "4_Implementation_evidence.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        tar = subprocess.run(["git", "archive", "--format=zip", "HEAD"], cwd=ROOT, capture_output=True, check=True).stdout
        with zipfile.ZipFile(io.BytesIO(tar)) as code:
            for info in code.infolist():
                if not info.is_dir():
                    z.writestr(f"code/{info.filename}", code.read(info))
        for r in RUNS + list(EXTRA_RUNS):
            for f in RUN_FILES:
                p = ROOT / "runs" / r / f
                if p.exists():
                    z.write(p, f"runs/{r}/{f}")
        for p in sorted((ROOT / "logs").glob("*.log")):
            if p.name.startswith(("queue", "eval_")):
                z.write(p, f"logs/{p.name}")
        add_tree(z, ROOT / "results", "results")
        add_tree(z, ROOT / "figures", "figures")
        add_tree(z, ROOT / "build" / "evidence", "evidence")
        z.writestr("EVIDENCE.md", evidence_md(commit, runs))
    runs.to_csv(OUT / "runs_summary.csv", index=False)

    meta = json.loads((ROOT / "report" / "paper" / "meta.json").read_text(encoding="utf-8"))
    (OUT / "README.txt").write_text(
        "MAMQ-Net under real-world image degradations: implementation, modification and re-evaluation\n\n"
        "1_Report_MAMQ-Net_robustness.pdf   project report: the paper and its method, our implementation, the two\n"
        "                                    modifications and their controls, recomputed results, findings\n"
        "2_Poster_MAMQ-Net_robustness.pdf   A0 poster of the whole study (PNG preview alongside)\n"
        "3_Paper_MAMQ-Net_NeurIPS2026.pdf   the implemented paper (Jia et al., NeurIPS 2026)\n"
        "4_Implementation_evidence.zip      code at the reported commit, per-run configs and training logs, evaluation\n"
        "                                    logs, per-image results, all tables and figures; start with EVIDENCE.md\n"
        "runs_summary.csv                   training time, final loss and checkpoint hash of every run\n\n"
        f"Code repository:      https://{meta['repo']}  (commit {commit[:7]})\n"
        f"Interactive results:  https://{meta['space']}\n", encoding="utf-8")
    total = sum(p.stat().st_size for p in OUT.iterdir())
    print(f"wrote {OUT} ({total / 2**20:.1f} MB):")
    for p in sorted(OUT.iterdir()):
        print(f"  {p.name:42s} {p.stat().st_size / 2**20:6.1f} MB")
    if a.copy_to:
        a.copy_to.mkdir(parents=True, exist_ok=True)
        for p in OUT.iterdir():
            shutil.copy(p, a.copy_to / p.name)
        print(f"copied to {a.copy_to}")


if __name__ == "__main__":
    main()
