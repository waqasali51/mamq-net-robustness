"""Datasets for training and evaluation.

The training pipeline reproduces IMDLBenCo's ManiDataset exactly (the pipeline the MAMQ-Net
authors used): IMDLBenCo's train augmentations -> edge-mask generation -> resize to 512 ->
ImageNet normalisation. The variants only add steps to it:

- aug="orig"   (A): IMDLBenCo augmentations unchanged (incl. JPEG QF 70-100 at p=0.2).
- aug="strong" (B, C, D): IMDLBenCo augmentations without their JPEG step, followed by
  `degrade.strong_degrade` (rescale and/or JPEG QF 50-100), a superset of the original.
- paired=True  (C, D): also returns a heavily degraded second view of the same augmented
  sample (`degrade.heavy_degrade`), so the masks are identical for both views.
- DQT descriptors are always returned; only variant D feeds them to the model.

Image lists are JSON files of [image, mask] paths relative to the data root
(written by scripts/prepare_data.py).
"""
from __future__ import annotations

import json
from pathlib import Path

import albumentations as albu
import cv2
import numpy as np
import torch
from IMDLBenCo.transforms import EdgeMaskGenerator, get_albu_transforms
from PIL import Image
from torch.utils.data import Dataset

from . import degrade


def load_list(list_path: str | Path, data_root: str | Path) -> list[tuple[Path, Path]]:
    root = Path(data_root)
    return [(root / a, root / b) for a, b in json.loads(Path(list_path).read_text())]


def _read(img_path: Path, mask_path: Path):
    im = Image.open(img_path)
    qt = {k: list(v) for k, v in im.quantization.items()} if im.format == "JPEG" else None
    img = np.asarray(im.convert("RGB"))
    m = np.asarray(Image.open(mask_path).convert("RGB"))
    assert img.shape == m.shape, f"size mismatch {img_path} {img.shape} vs {m.shape}"
    return img, m, qt


class ForgeryDataset(Dataset):
    def __init__(self, items, size=512, train=False, aug="orig", paired=False, condition="clean",
                 edge_width=7, seed=0):
        self.items, self.size, self.train, self.aug, self.paired = items, size, train, aug, paired
        self.condition, self.seed = condition, seed
        self.edge = EdgeMaskGenerator(edge_width)
        self.post = get_albu_transforms("resize", output_size=(size, size))
        common = get_albu_transforms("train") if train else None
        if common is not None and aug == "strong":  # drop IMDLBenCo's JPEG step; strong_degrade replaces it
            common = albu.Compose([t for t in common.transforms if not isinstance(t, albu.ImageCompression)])
        self.common = common

    def __len__(self):
        return len(self.items)

    def _rng(self, idx):
        # Seeded from torch's per-worker generator (itself derived from the DataLoader generator),
        # so degradations differ every epoch with persistent workers yet are reproducible per seed.
        return np.random.default_rng([self.seed, idx, int(torch.randint(0, 2**31 - 1, (1,)))])

    def _finish(self, img, gt3, qt):
        gt = (gt3.mean(axis=2) > 127.5).astype(np.float32)
        edge = self.edge(gt)[0][0]
        r = self.post(image=img, masks=[gt, edge])
        return r["image"], r["masks"][0][None].float(), r["masks"][1][None].float(), torch.from_numpy(degrade.qt_vector(qt))

    def __getitem__(self, idx):
        img_path, mask_path = self.items[idx]
        img, gt3, qt = _read(img_path, mask_path)
        out = {"name": img_path.name}
        if self.train:
            rng = self._rng(idx)
            if self.common is not None:
                r = self.common(image=img, mask=gt3)
                img, gt3 = r["image"], r["mask"]
                # IMDLBenCo's own random JPEG (variant A) leaves no table; resampling keeps the source one
            if self.aug == "strong":
                d = degrade.strong_degrade(img, rng)
                img, qt = d.image, (d.qtables or qt)
            x, m, e, q = self._finish(img, gt3, qt)
            out.update(image=x, mask=m, edge_mask=e, qt=q)
            if self.paired:
                d2 = degrade.heavy_degrade(img, rng)
                x2, _, _, q2 = self._finish(d2.image, gt3, d2.qtables)
                out.update(image2=x2, qt2=q2)
        else:
            d = degrade.apply_condition(img, self.condition, seed=self.seed * 100003 + idx)
            if d.image.shape[:2] != gt3.shape[:2]:  # scale{s}: the mask follows the image (IMDLBenCo
                gt3 = cv2.resize(gt3, d.image.shape[1::-1], interpolation=cv2.INTER_NEAREST)  # transforms both)
            # DQT = tables of the most recent JPEG encode in the image's history (same rule as training)
            x, m, e, q = self._finish(d.image, gt3, d.qtables or qt)
            out.update(image=x, mask=m, edge_mask=e, qt=q)
        return out
