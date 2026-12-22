"""Train one MAMQ-Net variant on CASIAv2 (tampered images) from a YAML config.

Usage (from the repo root): python scripts/launch.py configs/A_baseline.yaml
(the launcher snapshots the code into runs/<name>/code and starts this module from there).

Optimiser and schedule follow the authors' script (AdamW, lr 1e-4 -> 5e-7 cosine with linear
warm-up, weight decay 0.05 except biases/norms, edge-mask width 7, 512x512 inputs) with the
paper's batch size of 32. Mixed precision is bf16 (fp16 is slower on this GPU, see README).
No checkpoint selection on test data: the final-epoch weights are the result.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from timm.optim import create_optimizer_v2
from torch.utils.data import DataLoader

from .data import ForgeryDataset, load_list
from .evaluate import DATA_ROOT, LISTS, evaluate
from .model import MAMQX, QueryCentering, query_consistency, query_spread


def lr_at(epoch_f, cfg):
    w, E, lr, lo = cfg["warmup_epochs"], cfg["epochs"], cfg["lr"], cfg["min_lr"]
    if epoch_f < w:
        return lr * epoch_f / w
    return lo + (lr - lo) * 0.5 * (1.0 + math.cos(math.pi * (epoch_f - w) / (E - w)))


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test: stop after N micro-batches")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(cfg, indent=2))
    seed_all(cfg["seed"])
    torch.backends.cudnn.benchmark = True
    dev = "cuda"

    items = load_list(LISTS / cfg["train_list"], DATA_ROOT)
    ds = ForgeryDataset(items, train=True, aug=cfg["aug"], paired=cfg["paired"], seed=cfg["seed"])
    g = torch.Generator().manual_seed(cfg["seed"])
    dl = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=True, generator=g,
                    num_workers=cfg["workers"], pin_memory=True, persistent_workers=True)

    model = MAMQX(dqt_film=cfg["dqt_film"]).to(dev).train()
    # cons_center: "batch" (C, D), "ema" (the abandoned running-mean centring) or null (raw cosine)
    mode = cfg.get("cons_center")
    centering = QueryCentering().to(dev) if cfg["paired"] and cfg["cons_weight"] > 0 and mode in ("ema", True) else None
    opt = create_optimizer_v2(model, "adamw", lr=cfg["lr"], weight_decay=cfg["weight_decay"], betas=(0.9, 0.999))
    start = 0
    ck = run / "last.pt"
    if ck.exists():  # resume after an interruption
        s = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); start = s["epoch"] + 1
        if centering is not None and "centering" in s:
            centering.load_state_dict(s["centering"])
        print(f"resumed at epoch {start}", flush=True)

    log_path, curve_path = run / "train_log.csv", run / "eval_curve.csv"
    accum, steps_per_epoch = cfg["accum"], len(dl)
    use_qt = cfg["dqt_film"]
    for epoch in range(start, cfg["epochs"]):
        t0, n_img, sums = time.time(), 0, {"loss": 0.0, "seg": 0.0, "edge": 0.0, "cons": 0.0, "qspread": 0.0}
        opt.zero_grad(set_to_none=True)
        for it, b in enumerate(dl):
            for gp in opt.param_groups:
                gp["lr"] = lr_at(epoch + it / steps_per_epoch, cfg)
            x, m, e, q = (b[k].to(dev, non_blocking=True) for k in ("image", "mask", "edge_mask", "qt"))
            B = x.shape[0]
            if cfg["paired"]:  # both views in one batch: [clean-ish | heavy]
                x = torch.cat([x, b["image2"].to(dev, non_blocking=True)])
                m, e, q = torch.cat([m, m]), torch.cat([e, e]), torch.cat([q, b["qt2"].to(dev)])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x, m, e, qt=q if use_qt else None)
            loss = out["loss"]
            cons = torch.zeros((), device=dev)
            if cfg["paired"] and cfg["cons_weight"] > 0:
                qs = out["queries"]
                cons = query_consistency([t[B:] for t in qs], [t[:B] for t in qs],
                                         centering if centering is not None else mode if mode == "batch" else None)
                loss = loss + cfg["cons_weight"] * cons
                if centering is not None:
                    centering.update([t[:B] for t in qs])
            (loss / accum).backward()
            if (it + 1) % accum == 0:
                if cfg.get("clip_grad"):  # upstream trains without clipping (null in all configs)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad"])
                opt.step(); opt.zero_grad(set_to_none=True)
            n_img += x.shape[0]
            sums["loss"] += out["loss"].item(); sums["seg"] += out["seg_loss"].item()
            sums["edge"] += out["edge_loss"].item(); sums["cons"] += cons.item()
            sums["qspread"] += query_spread([t[:B] for t in out["queries"]]).item()
            if it % 50 == 0:
                print(f"ep {epoch} it {it}/{steps_per_epoch} loss {out['loss'].item():.4f} cons {cons.item():.4f} spread {sums['qspread'] / (it + 1):.4f} "
                      f"lr {opt.param_groups[0]['lr']:.2e} {n_img / (time.time() - t0):.1f} img/s", flush=True)
            if args.max_steps and it + 1 >= args.max_steps:
                break
        n = it + 1
        row = {"epoch": epoch, **{k: v / n for k, v in sums.items()}, "lr": opt.param_groups[0]["lr"],
               "sec": round(time.time() - t0, 1), "img_per_s": round(n_img / (time.time() - t0), 2)}
        new = not log_path.exists()
        with log_path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader() if new else None; w.writerow(row)
        print(json.dumps(row), flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch,
                    **({"centering": centering.state_dict()} if centering is not None else {})}, ck)
        # monitoring curve on the test set (never used to pick a checkpoint)
        last = epoch + 1 == cfg["epochs"] or args.max_steps
        if (epoch + 1) % cfg["eval_every"] == 0 or last:
            for cond in cfg["eval_conditions"]:
                r = evaluate(model, "casia1", cond, use_qt=use_qt, limit=40 if args.max_steps else None,
                             amp=True)  # bf16 monitoring only; final numbers come from evaluate.py (fp32)
                crow = {"epoch": epoch, "condition": cond, "f1": float(np.mean([z["f1"] for z in r]))}
                new = not curve_path.exists()
                with curve_path.open("a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(crow)); w.writeheader() if new else None; w.writerow(crow)
                print(f"[curve] epoch {epoch} casia1/{cond} F1={crow['f1']:.4f}", flush=True)
        if args.max_steps:
            break
    torch.save(model.state_dict(), run / "model_final.pt")
    (run / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
