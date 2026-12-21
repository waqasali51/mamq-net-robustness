"""Image degradations: the robustness test conditions and the training-time augmentations.

Every degradation works on uint8 RGB arrays (H, W, 3), keeps the image size unchanged
(so the ground-truth mask stays aligned), and reports the JPEG quantisation tables of the
last real JPEG encode. Unlike albumentations' in-memory compression, JPEG here is a real
libjpeg encode/decode through PIL, so the tables a model would read from a file header
are available (used by the DQT-FiLM variant).
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

QT_DIM = 2 * 64 + 1  # luma table, chroma table, "is JPEG" flag


@dataclass
class Degraded:
    image: np.ndarray            # uint8 RGB, same size as input
    qtables: dict | None = None  # {0: [64 ints], 1: [64 ints]} from the last JPEG encode, if any


def jpeg(img: np.ndarray, quality: int) -> Degraded:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    im = Image.open(buf)
    q = {k: list(v) for k, v in im.quantization.items()}
    return Degraded(np.asarray(im.convert("RGB")).copy(), q)


def rescale(img: np.ndarray, scale: float) -> np.ndarray:
    """Down-scale by `scale` (INTER_AREA). `chain` scales the result back up afterwards."""
    h, w = img.shape[:2]
    sh, sw = max(8, round(h * scale)), max(8, round(w * scale))
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    return small


def upsize(img: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    return cv2.resize(img, (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR)


def blur(img: np.ndarray, k: int) -> np.ndarray:
    return cv2.GaussianBlur(img, (k, k), 0)


def noise(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    out = img.astype(np.float32) + rng.normal(0.0, sigma, img.shape).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def chain(img: np.ndarray, scale: float | None = None, quality: int | None = None) -> Degraded:
    """Social-media style chain: optional down-scale -> optional JPEG at that size -> back to original size."""
    hw = img.shape[:2]
    out, q = img, None
    if scale is not None and scale < 1.0:
        out = rescale(out, scale)
    if quality is not None:
        d = jpeg(out, quality)
        out, q = d.image, d.qtables
    if out.shape[:2] != hw:
        out = upsize(out, hw)
    return Degraded(out, q)


# ---------------------------------------------------------------- test conditions
CONDITIONS = ["clean", "jpeg90", "jpeg70", "jpeg50", "scale0.75", "scale0.5", "social", "blur7", "noise11"]
CONDITION_LABELS = {
    "clean": "Clean", "jpeg90": "JPEG QF90", "jpeg70": "JPEG QF70", "jpeg50": "JPEG QF50",
    "scale0.75": "Rescale ×0.75", "scale0.5": "Rescale ×0.5", "social": "Social (×0.75 + QF70)",
    "blur7": "Blur k=7", "noise11": "Noise σ=11",
}


def apply_condition(img: np.ndarray, cond: str, seed: int = 0) -> Degraded:
    """Deterministic test-time degradation `cond` (see CONDITIONS)."""
    if cond == "clean":
        return Degraded(img)
    if m := re.fullmatch(r"jpeg(\d+)", cond):
        return jpeg(img, int(m.group(1)))
    if m := re.fullmatch(r"scale([\d.]+)", cond):
        return chain(img, scale=float(m.group(1)))
    if cond == "social":
        return chain(img, scale=0.75, quality=70)
    if m := re.fullmatch(r"blur(\d+)", cond):
        return Degraded(blur(img, int(m.group(1))))
    if m := re.fullmatch(r"noise(\d+)", cond):
        return Degraded(noise(img, float(m.group(1)), np.random.default_rng(seed)))
    raise ValueError(cond)


# ---------------------------------------------------------------- training augmentations
def strong_degrade(img: np.ndarray, rng: np.random.Generator) -> Degraded:
    """Variant B: post-processing matched to the robustness tests.

    With p=0.4 down-scale by U(0.5, 1.0); with p=0.6 JPEG at QF U(50, 100). Both stay in the
    same chain, so a sample can be rescaled, compressed, both, or untouched (p=0.24).
    """
    scale = float(rng.uniform(0.5, 1.0)) if rng.random() < 0.4 else None
    quality = int(rng.integers(50, 101)) if rng.random() < 0.6 else None
    return chain(img, scale=scale, quality=quality)


def heavy_degrade(img: np.ndarray, rng: np.random.Generator) -> Degraded:
    """Variant C/D second view: heavy social-media style post-processing (always applied)."""
    return chain(img, scale=float(rng.uniform(0.5, 0.8)), quality=int(rng.integers(45, 61)))


def qt_vector(qtables: dict | None) -> np.ndarray:
    """Fixed-length DQT descriptor: 64 luma + 64 chroma entries scaled to [0, 1], plus an is-JPEG flag."""
    v = np.zeros(QT_DIM, dtype=np.float32)
    if qtables:
        luma = np.asarray(qtables.get(0, [0] * 64), dtype=np.float32)[:64]
        chroma = np.asarray(qtables.get(1, qtables.get(0, [0] * 64)), dtype=np.float32)[:64]
        v[:64], v[64:128], v[128] = luma / 255.0, chroma / 255.0, 1.0
    return v
