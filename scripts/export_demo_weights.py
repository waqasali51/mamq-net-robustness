"""Export trained runs as self-contained half-precision checkpoints for the demo.

Usage (repo root): python scripts/export_demo_weights.py A_baseline B_strongaug D_dqtfilm ...
Writes demo/weights/<run>.pt = {"state_dict": fp16 weights, "config": training config, "run": name}
and checks that the exported model predicts the same mask as the original (max |diff| reported).
"""
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path.cwd()))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from mamqx.evaluate import DATA_ROOT, LISTS, load_run  # noqa: E402
from mamqx.data import _read, load_list  # noqa: E402
from mamqx.infer import load_model, predict  # noqa: E402

out = Path("demo/weights"); out.mkdir(parents=True, exist_ok=True)
img_path, mask_path = load_list(LISTS / "casia1.json", DATA_ROOT)[12]
rgb, _, qt = _read(img_path, mask_path)
for run in sys.argv[1:]:
    model, cfg = load_run(Path("runs") / run, device="cpu")
    model.eval()
    sd = {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}
    torch.save({"state_dict": sd, "config": cfg, "run": run}, out / f"{run}.pt")
    ref = predict(model, rgb, qt)
    m2, _ = load_model(out / f"{run}.pt")
    diff = np.abs(predict(m2, rgb, qt) - ref)
    print(f"{run}: {(out / f'{run}.pt').stat().st_size / 2**20:.0f} MB, max |prob diff| fp16 vs fp32 "
          f"{diff.max():.4f}, mask agreement {((predict(m2, rgb, qt) > .5) == (ref > .5)).mean():.4f}")
    (out / f"{run}.json").write_text(json.dumps(cfg, indent=1))
