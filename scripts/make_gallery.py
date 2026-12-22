"""Precompute the side-by-side gallery for the report: predicted masks of every model on a seeded random
sample of test images under a few attacks, with per-image F1.

Usage (repo root): python scripts/make_gallery.py [--per-dataset 4] [--seed 7] [--out report/gallery]
                   [--side 320] [--conds clean jpeg50 blur11 social social_heavy]
The demo Space uses: --per-dataset 10 --side 256 --out build/space_gallery
                     --conds clean jpeg70 jpeg50 blur11 noise23 social social_heavy
Writes report/gallery/<dataset>_<idx>_<condition>.jpg (one strip: input | ground truth | each model, in
the order of gallery.json "runs") and report/gallery/gallery.json (per-image F1 of every model).
Images are drawn at random (seed fixed) from each test set, not picked by result. Predictions use the
evaluation pipeline in fp32 (mamqx.data.ForgeryDataset, the same seeds as mamqx.evaluate), so the F1
shown equals the per-image F1 in results/per_image.
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path.cwd()))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from mamqx.data import ForgeryDataset, load_list  # noqa: E402
from mamqx.evaluate import DATA_ROOT, LISTS, load_run  # noqa: E402
from mamqx.metrics import batch_metrics  # noqa: E402

RUNS = ["A_baseline", "B_strongaug", "C0_pairedctrl", "C_consistency", "D_dqtfilm"]
CONDS = ["clean", "jpeg50", "blur11", "social", "social_heavy"]
DATASETS = ["casia1", "columbia", "coverage"]
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
SIDE = 320


def to_rgb(x):
    return (np.clip(x.permute(1, 2, 0).numpy() * STD + MEAN, 0, 1) * 255).astype(np.uint8)


def overlay(rgb, prob):
    tint = np.array([238, 60, 150], np.float32)
    a = (0.35 + 0.5 * np.clip(prob, 0, 1))[..., None] * (prob[..., None] > 0.5)
    return (rgb.astype(np.float32) * 0.6 * (1 - a) + tint * a).clip(0, 255).astype(np.uint8)


def tile(arr):
    return np.asarray(Image.fromarray(arr).resize((SIDE, SIDE), Image.BILINEAR).convert("RGB"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-dataset", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="report/gallery")
    ap.add_argument("--side", type=int, default=SIDE)
    ap.add_argument("--conds", nargs="+", default=CONDS)
    a = ap.parse_args()
    SIDE, CONDS = a.side, a.conds
    out = Path(a.out)
    if out.exists():
        for f in out.iterdir():
            f.unlink()
    out.mkdir(parents=True, exist_ok=True)
    runs = [r for r in RUNS if (Path("runs") / r / "model_final.pt").exists()]
    rng = np.random.default_rng(a.seed)
    picks = {ds: sorted(rng.choice(len(load_list(LISTS / f"{ds}.json", DATA_ROOT)), a.per_dataset, replace=False).tolist())
             for ds in DATASETS}
    meta = {"runs": runs, "conditions": CONDS, "datasets": DATASETS, "picks": picks, "items": []}
    probs, tiles = {}, {}
    for r in runs:
        model, cfg = load_run(Path("runs") / r)
        model.eval()
        for ds in DATASETS:
            items = load_list(LISTS / f"{ds}.json", DATA_ROOT)
            for c in CONDS:
                dset = ForgeryDataset(items, condition=c)
                for i in picks[ds]:
                    b = dset[i]
                    x = b["image"][None].cuda()
                    m, e = b["mask"][None].cuda(), b["edge_mask"][None].cuda()
                    qt = b["qt"][None].cuda() if cfg.get("dqt_film") else None
                    with torch.no_grad():
                        p = model(x, m, e, qt=qt)["pred"]
                    f1 = float(batch_metrics(p, m)["f1"][0])
                    key = f"{ds}_{i:04d}_{c}"
                    rgb = to_rgb(b["image"])
                    if r == runs[0]:
                        tiles[key] = [tile(rgb), tile((b["mask"][0].numpy() * 255).astype(np.uint8))]
                    tiles[key].append(tile(overlay(rgb, p[0, 0].float().cpu().numpy())))
                    probs.setdefault(key, {"key": key, "dataset": ds, "index": i, "condition": c,
                                           "image": b["name"], "f1": {}})
                    probs[key]["f1"][r] = round(f1, 4)
        del model; torch.cuda.empty_cache()
        print("done", r, flush=True)
    for key, ts in tiles.items():  # tiles abut (no gap) so a page can show tile k by background-position
        Image.fromarray(np.concatenate(ts, axis=1)).save(out / f"{key}.jpg", quality=84)
    meta["items"] = list(probs.values())
    (out / "gallery.json").write_text(json.dumps(meta, indent=1))
    print(f"{len(meta['items'])} panels x {len(runs)} models -> {out}")
