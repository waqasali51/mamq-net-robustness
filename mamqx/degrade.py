"""Image degradations: the robustness test conditions and the training-time augmentations.

Every degradation works on uint8 RGB arrays (H, W, 3), keeps the image size unchanged
(so the ground-truth mask stays aligned), and reports the JPEG quantisation tables of the
last real JPEG encode. Unlike albumentations' in-memory compression, JPEG here is a real
libjpeg encode/decode through PIL, so the tables a model would read from a file header
are available (used by the DQT-FiLM variant).
"""
from __future__ import annotations

import io
import random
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
# Two families, kept apart in every table.
#
# PAPER protocol: the attacks of the paper's robustness study (Appendix F/G, Tables 11-13), implemented
# as the authors run them: IMDLBenCo's robustness wrappers on albumentations 1.3, applied to the full-size
# tampered image before the 512x512 resize.
#   jpeg{q}   q in 100..50  : albu.JpegCompression(quality_lower=q-1, quality_upper=q) (OpenCV encode,
#                             quality drawn from {q-1, q}); re-implemented below with the identical calls
#                             so the quantisation tables can be read back (checked equal to albu in tests)
#   blur{k}   k in 3..23    : albu.GaussianBlur(blur_limit=(k, k)), sigma derived from k by OpenCV
#   noise{v}  v in 3..23    : albu.GaussNoise(var_limit=(v, v)). NOTE: v is a variance (sigma = sqrt(v),
#                             about 1.7-4.8 grey levels); the paper's text calls it a standard deviation,
#                             but the code that produced its numbers treats it as a variance.
#   scale{s}  s in .5,.75,1.25,1.5 : resize by s (cv2 INTER_LINEAR). The paper does not give the
#                             interpolation; this is the albumentations/OpenCV default.
# EXTENSION (Appendix M stress test, ours): social-media chains = down-scale, JPEG at that size, and
# back to the original size: social (x0.75, QF70) and social_heavy (x0.5, QF50).
PAPER_JPEG = [100, 90, 80, 70, 60, 50]
PAPER_BLUR = [3, 7, 11, 15, 19, 23]
PAPER_NOISE = [3, 7, 11, 15, 19, 23]
PAPER_SCALE = [0.5, 0.75, 1.25, 1.5]
PAPER_CONDITIONS = (["clean"] + [f"jpeg{q}" for q in PAPER_JPEG] + [f"blur{k}" for k in PAPER_BLUR]
                    + [f"noise{v}" for v in PAPER_NOISE] + [f"scale{s}" for s in PAPER_SCALE])
EXT_CONDITIONS = ["social", "social_heavy"]
CONDITIONS = PAPER_CONDITIONS + EXT_CONDITIONS
FAMILY = {c: ("clean" if c == "clean" else re.match(r"[a-z_]+?(?=\d|$)", c).group(0)) for c in CONDITIONS}
FAMILY.update(social="social", social_heavy="social")


def _label(c: str) -> str:
    if c == "clean":
        return "Clean"
    if c == "social":
        return "Social (×0.75 + QF70)"
    if c == "social_heavy":
        return "Social heavy (×0.5 + QF50)"
    k, v = re.fullmatch(r"([a-z]+)([\d.]+)", c).groups()
    return {"jpeg": f"JPEG QF{v}", "blur": f"Blur k={v}", "noise": f"Noise var={v}", "scale": f"Scale ×{v}"}[k]


CONDITION_LABELS = {c: _label(c) for c in CONDITIONS}


def jpeg_imdlbenco(img: np.ndarray, q: int, rng: random.Random) -> Degraded:
    """IMDLBenCo JpegCompressionWrapper(q): albumentations 1.3 image_compression, call for call.

    albu draws quality = random.randint(q-1, q) and round-trips the uint8 array through cv2.imencode /
    cv2.imdecode (an RGB array passed where OpenCV expects BGR, exactly as albu does). The tables are
    read back from the encoded bytes.
    """
    quality = rng.randint(q - 1, q)
    ok, buf = cv2.imencode(".jpg", img, (int(cv2.IMWRITE_JPEG_QUALITY), quality))
    assert ok
    tables = {k: list(v) for k, v in Image.open(io.BytesIO(buf.tobytes())).quantization.items()}
    return Degraded(cv2.imdecode(buf, cv2.IMREAD_UNCHANGED), tables)


def noise_imdlbenco(img: np.ndarray, var: float, rs: np.random.RandomState) -> np.ndarray:
    """IMDLBenCo GaussianNoiseWrapper(var): albu.GaussNoise(var_limit=(var, var)), per channel, mean 0,
    sigma = sqrt(var); float add, then albu's @clipped (clip to [0, 255], truncating cast)."""
    gauss = rs.normal(0.0, var ** 0.5, img.shape)
    return np.clip(img.astype(np.float32) + gauss, 0, 255).astype(np.uint8)


def resize_by(img: np.ndarray, s: float) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.resize(img, (max(8, round(w * s)), max(8, round(h * s))), interpolation=cv2.INTER_LINEAR)


def apply_condition(img: np.ndarray, cond: str, seed: int = 0) -> Degraded:
    """Deterministic (per seed) test-time degradation `cond` (see CONDITIONS).

    Only scale{s} changes the image size; the caller resizes the mask to match (nearest neighbour).
    """
    if cond == "clean":
        return Degraded(img)
    if m := re.fullmatch(r"jpeg(\d+)", cond):
        return jpeg_imdlbenco(img, int(m.group(1)), random.Random(seed))
    if m := re.fullmatch(r"blur(\d+)", cond):
        return Degraded(blur(img, int(m.group(1))))
    if m := re.fullmatch(r"noise(\d+)", cond):
        return Degraded(noise_imdlbenco(img, float(m.group(1)), np.random.RandomState(seed % 2**32)))
    if m := re.fullmatch(r"scale([\d.]+)", cond):
        return Degraded(resize_by(img, float(m.group(1))))
    if cond == "social":
        return chain(img, scale=0.75, quality=70)
    if cond == "social_heavy":
        return chain(img, scale=0.5, quality=50)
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
