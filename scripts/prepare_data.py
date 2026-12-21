"""Unpack the raw downloads and write the image/mask lists in data_lists/.

Usage (repo root): python scripts/prepare_data.py [casia2 casia1 columbia coverage]

- casia2   CASIA v2.0 with SunnyHaze's corrected masks: Tp/<name>, Gt/<stem>_gt.png. Training set.
- casia1   CASIA v1.0 "Modified Tp" + namtpham masks <stem>_gt.png. The one image without a
           mask (Sp_D_NRN_A_cha0011_sec0011_0542) is dropped, leaving the paper's 920.
- columbia Columbia uncompressed splicing (180 TIFF). Masks come from the official edge-mask
           files: the green region is the spliced part (from the second camera).
- coverage COVERAGE (100 forged TIFF) from the authors' OneDrive zip: image/<n>t.tif, mask/<n>forged.tif
  (9 masks at the wrong size are resized to their image, nearest neighbour).

Each list is a JSON array of [image, mask] paths relative to data/extract/. A size check runs
on every pair, and data_lists/README.md records the counts.
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW, EXT, LISTS = ROOT / "data" / "raw", ROOT / "data" / "extract", ROOT / "data_lists"


def unzip(zp: Path, dest: Path):
    if not dest.exists():
        print(f"unzip {zp.name} -> {dest.relative_to(ROOT)}")
        zipfile.ZipFile(zp).extractall(dest)


def write(name: str, pairs: list[tuple[Path, Path]], fix_dir: Path | None = None):
    """Keep pairs whose image and mask sizes agree. With fix_dir, a mismatched mask is instead resized
    to the image (nearest neighbour) and saved there; used for COVERAGE, whose release ships 9 masks
    at the wrong size (all three masks of those images disagree with the image, a dataset fault)."""
    ok = []
    for img, m in pairs:
        a, b = Image.open(img).size, Image.open(m).size
        if a != b and fix_dir is not None:
            fix_dir.mkdir(parents=True, exist_ok=True)
            fixed = fix_dir / m.name.replace(".tif", ".png")
            Image.open(m).convert("L").resize(a, Image.NEAREST).save(fixed)
            print(f"  [{name}] mask resized to image: {img.name} {b} -> {a}")
            m = fixed
        elif a != b:
            print(f"  [{name}] size mismatch skipped: {img.name} {a} vs {b}")
            continue
        ok.append([img.relative_to(EXT).as_posix(), m.relative_to(EXT).as_posix()])
    LISTS.mkdir(exist_ok=True)
    (LISTS / f"{name}.json").write_text(json.dumps(ok, indent=0))
    print(f"{name}: {len(ok)} pairs")
    return len(ok)


def casia2():
    unzip(RAW / "CASIA2.0_revised_corrected.zip", EXT / "CASIA2")
    tp = next(p for p in (EXT / "CASIA2").rglob("Tp") if p.is_dir())
    gt = next(p for p in (EXT / "CASIA2").rglob("Gt") if p.is_dir())
    pairs = []
    for img in sorted(tp.iterdir()):
        if img.suffix.lower() in (".jpg", ".tif", ".bmp", ".png"):
            m = gt / f"{img.stem}_gt.png"
            if m.exists():
                pairs.append((img, m))
            else:
                print(f"  [casia2] no mask for {img.name}")
    return write("casia2_train", pairs)


def casia1():
    unzip(RAW / "CASIA1.zip", EXT / "CASIA1")
    inner = EXT / "CASIA1" / "CASIA 1.0 dataset"
    unzip(inner / "Modified Tp.zip", EXT / "CASIA1_tp")
    unzip(RAW / "CASIA1_groundtruth.zip", EXT / "CASIA1_gt")
    gt = EXT / "CASIA1_gt" / "CASIA 1.0 groundtruth"
    pairs = []
    for sub in ("CM", "Sp"):
        for img in sorted((EXT / "CASIA1_tp" / "Tp" / sub).glob("*.jpg")):
            m = gt / sub / f"{img.stem}_gt.png"
            if m.exists():
                pairs.append((img, m))
            else:
                print(f"  [casia1] no mask for {img.name} (dropped)")
    return write("casia1", pairs)


def columbia():
    unzip(RAW / "columbia.zip", EXT / "columbia")
    base = EXT / "columbia" / "Columbia Uncompressed Image Splicing Detection" / "4cam_splc"
    out = EXT / "columbia_masks"
    out.mkdir(exist_ok=True)
    pairs = []
    for img in sorted((base / "4cam_splc").glob("*.tif")):
        em = np.asarray(Image.open(base / "edgemask" / f"{img.stem}_edgemask.jpg").convert("RGB")).astype(int)
        r, g, b = em[..., 0], em[..., 1], em[..., 2]
        mask = ((g > 100) & (g > r + 50) & (g > b + 50)).astype(np.uint8) * 255  # green = spliced region
        mp = out / f"{img.stem}.png"
        Image.fromarray(mask).save(mp)
        pairs.append((img, mp))
    return write("columbia", pairs)


def coverage():
    zips = sorted(RAW.glob("*OneDrive*.zip")) + sorted(RAW.glob("COVERAGE*.zip"))
    if not zips:
        print("coverage: no zip in data/raw (download it from the authors' OneDrive folder; see README)")
        return 0
    unzip(zips[0], EXT / "coverage")
    img_dir = next(p for p in (EXT / "coverage").rglob("image") if p.is_dir())
    mask_dir = next(p for p in (EXT / "coverage").rglob("mask") if p.is_dir())
    pairs = []
    for img in sorted(img_dir.glob("*t.tif"), key=lambda p: int(p.stem[:-1])):
        m = mask_dir / f"{img.stem[:-1]}forged.tif"
        if m.exists():
            pairs.append((img, m))
    return write("coverage", pairs, fix_dir=EXT / "coverage_masks_resized")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["casia2", "casia1", "columbia", "coverage"]
    counts = {n: globals()[n]() for n in todo}
    readme = LISTS / "README.md"
    old = json.loads(readme.read_text().split("```json")[1].split("```")[0]) if readme.exists() else {}
    old.update(counts)
    readme.write_text("# Image lists\n\nWritten by `scripts/prepare_data.py`; paths are relative to `data/extract/`.\n\n"
                      "```json\n" + json.dumps(old, indent=2) + "\n```\n")
