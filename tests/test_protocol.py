"""Parity checks: our evaluation reproduces the authors' IMDLBenCo test pipeline exactly.

Run from the repo root:  python tests/test_protocol.py   (needs the data lists; about 1 minute)

1. Each robustness attack equals the albumentations call the authors' IMDLBenCo wrappers make.
2. The full test-time sample (attack -> mask binarisation -> edge mask -> 512 resize -> normalise) equals
   IMDLBenCo's JsonDataset with the same common_transforms, tensor for tensor.
3. Metrics are IMDLBenCo's own evaluator classes (see mamqx/metrics.py); checked here on a toy case.
"""
import json
import random
import sys
import tempfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path.cwd()))

import albumentations as albu  # noqa: E402
import albumentations.augmentations.functional as albu_F  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from IMDLBenCo.datasets import JsonDataset  # noqa: E402
from PIL import Image  # noqa: E402

from mamqx import degrade  # noqa: E402
from mamqx.data import ForgeryDataset, load_list  # noqa: E402
from mamqx.evaluate import DATA_ROOT, LISTS  # noqa: E402
from mamqx.metrics import batch_metrics  # noqa: E402


def sample_images(n=4):
    items = []
    for ds in ("casia1", "columbia", "coverage"):
        if (LISTS / f"{ds}.json").exists():
            items += load_list(LISTS / f"{ds}.json", DATA_ROOT)[:n]
    return items


def test_attacks(items):
    for ip, _ in items[:6]:
        img = np.asarray(Image.open(ip).convert("RGB"))
        for q in degrade.PAPER_JPEG:  # fixed quality: compare the encode itself
            ours = degrade.jpeg_imdlbenco(img, q + 1, _FixedRandom(q)).image  # draws randint(q, q+1) -> q
            ref = albu.JpegCompression(quality_lower=q, quality_upper=q, p=1.0)(image=img)["image"]
            assert np.array_equal(ours, ref), f"jpeg{q} differs on {ip.name}"
        for k in degrade.PAPER_BLUR:
            ref = albu.GaussianBlur(blur_limit=(k, k), p=1.0)(image=img)["image"]
            assert np.array_equal(degrade.apply_condition(img, f"blur{k}").image, ref), f"blur{k}"
        for v in degrade.PAPER_NOISE:  # same draws -> same output (albu seeds its own RandomState from
            gauss = np.random.RandomState(123).normal(0.0, v ** 0.5, img.shape)  # python's random, so we
            ref = albu_F.gauss_noise(img, gauss)                                  # compare the formula)
            ours = degrade.noise_imdlbenco(img, v, np.random.RandomState(123))
            assert np.array_equal(ours, ref), f"noise{v}"
    flat = np.full((256, 256, 3), 128, np.uint8)  # and albu's own transform really uses sigma = sqrt(var)
    for v in degrade.PAPER_NOISE:
        sd = (albu.GaussNoise(var_limit=(v, v), p=1.0)(image=flat)["image"].astype(float) - 128).std()
        assert abs(sd - v ** 0.5) < 0.1, (v, sd)
    print(f"attacks: JPEG x{len(degrade.PAPER_JPEG)}, blur x{len(degrade.PAPER_BLUR)}, "
          f"noise x{len(degrade.PAPER_NOISE)} identical to albumentations on {min(6, len(items))} images")


class _FixedRandom(random.Random):
    def __init__(self, value):
        super().__init__(0); self.value = value

    def randint(self, a, b):
        assert a <= self.value <= b
        return self.value


def test_pipeline(items):
    with tempfile.TemporaryDirectory() as td:
        jp = Path(td) / "list.json"
        jp.write_text(json.dumps([[str(a), str(b)] for a, b in items]))
        for cond, common in [("clean", None), ("blur7", albu.Compose([albu.GaussianBlur(blur_limit=(7, 7), p=1.0)])),
                             ("blur15", albu.Compose([albu.GaussianBlur(blur_limit=(15, 15), p=1.0)]))]:
            ref = JsonDataset(str(jp), is_resizing=True, output_size=(512, 512), common_transforms=common, edge_width=7)
            ours = ForgeryDataset(items, size=512, train=False, condition=cond, edge_width=7)
            for i in range(len(items)):
                r, o = ref[i], ours[i]
                assert torch.equal(r["image"], o["image"]), f"image {cond} {i}"
                assert torch.equal(r["mask"].float(), o["mask"]), f"mask {cond} {i}"
                assert torch.equal(r["edge_mask"].float(), o["edge_mask"]), f"edge {cond} {i}"
    print(f"pipeline: image, mask and edge mask identical to IMDLBenCo JsonDataset on {len(items)} images x 3 conditions")


def test_metrics():
    gt = torch.zeros(2, 1, 4, 4); gt[0, 0, :2] = 1; gt[1, 0, 0, 0] = 1
    pr = torch.zeros(2, 1, 4, 4); pr[0, 0, :1] = 0.9; pr[0, 0, 3, 3] = 0.8; pr[1] = 0.1
    m = batch_metrics(pr, gt)
    # image 0: TP 4, FP 1, FN 4 -> F1 = 8/13, IoU = 4/9; image 1: nothing predicted -> 0
    assert abs(m["f1"][0] - 8 / 13) < 1e-5 and m["f1"][1] == 0, m
    assert abs(m["iou"][0] - 4 / 9) < 1e-5, m
    print("metrics: IMDLBenCo evaluators give the hand-computed values")


if __name__ == "__main__":
    its = sample_images()
    test_metrics()
    test_attacks(its)
    test_pipeline(its)
    print("ALL PARITY CHECKS PASSED")
