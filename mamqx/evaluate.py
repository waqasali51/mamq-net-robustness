"""Evaluate trained checkpoints on the test sets under clean and degraded conditions.

Usage (from the repo root):
  python -m mamqx.evaluate --runs A_baseline B_strongaug C_consistency \
      --datasets casia1 columbia coverage --conditions all
Writes results/per_image/<run>.csv (one row per image x condition) and results/summary.csv.

Inference is fp32 (no autocast) like the authors' test.py; pass --amp for the bf16 monitoring mode
that training uses for its intermediate curves. Conditions: degrade.PAPER_CONDITIONS (the paper's
robustness protocol) + degrade.EXT_CONDITIONS (our social-media stress test); "all" = both.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from . import degrade
from .data import ForgeryDataset, load_list
from .metrics import batch_metrics

from . import REPO_ROOT as ROOT
LISTS = ROOT / "data_lists"
DATA_ROOT = ROOT / "data" / "extract"


@torch.no_grad()
def evaluate(model, dataset_name, condition, device="cuda", batch_size=8, workers=4, use_qt=False, limit=None,
             amp=False):
    items = load_list(LISTS / f"{dataset_name}.json", DATA_ROOT)[:limit]
    ds = ForgeryDataset(items, train=False, condition=condition)
    dl = DataLoader(ds, batch_size=batch_size, num_workers=workers, persistent_workers=False)
    was_training = model.training
    model.eval()
    rows = []
    for b in dl:
        x, m, e = b["image"].to(device), b["mask"].to(device), b["edge_mask"].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = model(x, m, e, qt=b["qt"].to(device) if use_qt else None)
        met = batch_metrics(out["pred"], m)
        for i, n in enumerate(b["name"]):
            rows.append({"dataset": dataset_name, "condition": condition, "image": n,
                         **{k: float(v[i]) for k, v in met.items()}})
    model.train(was_training)
    return rows


def load_run(run_dir: Path, device="cuda"):
    from .model import MAMQX
    cfg = json.loads((run_dir / "config.json").read_text())
    model = MAMQX(dqt_film=cfg.get("dqt_film", False)).to(device)
    sd = torch.load(run_dir / "model_final.pt", map_location=device, weights_only=True)
    model.load_state_dict(sd)
    return model, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--datasets", nargs="+", default=["casia1", "columbia", "coverage"])
    ap.add_argument("--conditions", nargs="+", default=["all"])
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    conds = degrade.CONDITIONS if args.conditions == ["all"] else args.conditions
    out_dir = ROOT / "results" / "per_image"
    out_dir.mkdir(parents=True, exist_ok=True)
    for run in args.runs:
        model, cfg = load_run(ROOT / "runs" / run)
        rows = []
        for dsn in args.datasets:
            if not (LISTS / f"{dsn}.json").exists():
                print(f"skip {dsn}: no list"); continue
            for c in conds:
                t = time.time()
                r = evaluate(model, dsn, c, batch_size=args.batch_size, use_qt=cfg.get("dqt_film", False))
                rows += r
                print(f"{run:16s} {dsn:9s} {c:10s} F1={np.mean([x['f1'] for x in r]):.4f} "
                      f"IoU={np.mean([x['iou'] for x in r]):.4f} AUC={np.nanmean([x['auc'] for x in r]):.4f} "
                      f"({time.time() - t:.0f}s)", flush=True)
        df = pd.DataFrame(rows)
        df.insert(0, "run", run)
        f = out_dir / f"{run}.csv"
        if f.exists():  # merge: keep earlier rows for (dataset, condition) pairs not re-evaluated now
            old = pd.read_csv(f)
            redone = set(zip(df["dataset"], df["condition"]))
            old = old[[k not in redone for k in zip(old["dataset"], old["condition"])]]
            df = pd.concat([old, df], ignore_index=True)
        df.to_csv(f, index=False)
        del model
        torch.cuda.empty_cache()
    # summary over every evaluated run present
    allp = pd.concat([pd.read_csv(p) for p in sorted(out_dir.glob("*.csv"))])
    summ = allp.groupby(["run", "dataset", "condition"])[["f1", "iou", "auc"]].mean().reset_index()
    summ.to_csv(ROOT / "results" / "summary.csv", index=False)
    print(f"wrote results/summary.csv ({len(summ)} rows)")


if __name__ == "__main__":
    main()
