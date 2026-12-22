"""Single-image inference with the evaluation pipeline (resize to 512, ImageNet normalisation, fp32).

    from mamqx.infer import load_model, predict
    model, cfg = load_model("demo/weights/A_baseline.pt")
    prob = predict(model, rgb_uint8, qtables=None)       # HxW float32 in [0, 1], at the input size

Checkpoints written by scripts/export_demo_weights.py carry their config, so they load without the
pretrained ImageNet / NoisePrint++ files and without the runs/ folder.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from IMDLBenCo.transforms import get_albu_transforms

from . import degrade
from .model import MAMQX

_POST = get_albu_transforms("resize", output_size=(512, 512))


def load_model(path: str | Path, device: str = "cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = MAMQX(dqt_film=cfg.get("dqt_film", False), pretrained=False)
    model.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()})
    return model.to(device).eval(), cfg


@torch.no_grad()
def predict(model: MAMQX, rgb: np.ndarray, qtables: dict | None = None) -> np.ndarray:
    """Tamper probability map for an HxWx3 uint8 RGB image. `qtables` are the JPEG quantisation
    tables of the image (PIL `Image.quantization`), used only by models trained with DQT-FiLM."""
    dev = next(model.parameters()).device
    h, w = rgb.shape[:2]
    x = _POST(image=rgb, masks=[np.zeros((h, w), np.float32)] * 2)["image"][None].to(dev)
    z = torch.zeros(1, 1, 512, 512, device=dev)
    qt = torch.from_numpy(degrade.qt_vector(qtables))[None].to(dev)
    prob = model(x, z, z, qt=qt)["pred"][0, 0].float().cpu().numpy()
    return cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
