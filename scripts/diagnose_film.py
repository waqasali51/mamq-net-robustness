"""How much did DQT-FiLM learn to modulate? Reports, per level, the spread of gamma/beta across JPEG qualities.

Usage (repo root): python scripts/diagnose_film.py [--run D_dqtfilm]  -> results/tables/film_diagnosis.md
Feeds the quantisation tables of real JPEG encodes at QF 50-100 (and the no-JPEG descriptor) through the trained
FiLM network. gamma = 0 and beta = 0 mean "no change"; the head starts at exactly zero.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))

from mamqx.degrade import jpeg, qt_vector  # noqa: E402
from mamqx.model import NOISE_CHANNELS, QT_DIM, DQTFiLM  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="D_dqtfilm")
    a = ap.parse_args()
    sd = torch.load(Path("runs") / a.run / "last.pt", map_location="cpu", weights_only=False)
    sd = sd.get("model", sd.get("state_dict", sd))
    film = DQTFiLM()
    film.load_state_dict({k.split("film.", 1)[1]: v.float() for k, v in sd.items() if k.startswith("film.")})
    film.eval()
    img = (np.random.default_rng(0).random((64, 64, 3)) * 255).astype(np.uint8)
    descs, labels = [torch.zeros(QT_DIM)], ["no JPEG"]
    for q in (100, 90, 80, 70, 60, 50):
        descs.append(torch.as_tensor(qt_vector(jpeg(img, q).qtables))); labels.append(f"QF {q}")
    with torch.no_grad():
        out = film(torch.stack(descs))
    names = ["MNFM output"] + [f"noise stage {i}" for i in range(1, len(NOISE_CHANNELS))]
    rows = ["| Level | channels | mean abs gamma | max abs gamma | mean abs beta | change across JPEG qualities (std of gamma) |",
            "|---|---:|---:|---:|---:|---:|"]
    for n, c, (g, b) in zip(names, NOISE_CHANNELS, out):
        g, b = g.flatten(1), b.flatten(1)
        rows.append(f"| {n} | {c} | {g.abs().mean():.4f} | {g.abs().max():.4f} | {b.abs().mean():.4f} | "
                    f"{g.std(0).mean():.4f} |")
    txt = (f"DQT-FiLM after training ({a.run}): scale (gamma) and shift (beta) applied to the noise features, "
           f"averaged over channels for {', '.join(labels)}. Features are multiplied by 1 + gamma.\n\n" + "\n".join(rows) + "\n")
    Path("results/tables/film_diagnosis.md").write_text(txt, encoding="utf-8")
    print(txt)
