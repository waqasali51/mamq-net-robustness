#!/usr/bin/env bash
# Download pretrained weights and datasets used in this study.
# Usage: bash scripts/download.sh   (run from repo root; needs .venv with gdown)
set -euo pipefail
PY=.venv/Scripts/python.exe; [ -x "$PY" ] || PY=.venv/bin/python
mkdir -p pretrained data/raw

fetch() {  # url out expected_bytes
  local url=$1 out=$2 want=$3
  if [ -f "$out" ] && [ "$(stat -c%s "$out")" = "$want" ]; then echo "ok   $out"; return; fi
  echo "get  $out"; curl -L --fail --retry 5 -C - -o "$out" "$url"
  [ "$(stat -c%s "$out")" = "$want" ] || { echo "SIZE MISMATCH $out"; exit 1; }
}

# MiT-B3 ImageNet-1k weights (OpenMMLab layout; converted by scripts/convert_mit.py)
fetch https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/segformer/mit_b3_20220624-13b1141c.pth \
      pretrained/mit_b3_mmseg.pth 176457423
# TruFor weights (contain the Noiseprint++ extractor; extracted by scripts/extract_np.py)
fetch https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip pretrained/TruFor_weights.zip 260878690

# CASIA v2.0, corrected ground truth (Au/Tp/Gt), SunnyHaze/CASIA2.0-Corrected-Groundtruth
[ -f data/raw/CASIA2.0_revised_corrected.zip ] || \
  "$PY" -m gdown 1JN93ts7VxJ4bbJL9TlE9uxM3ZeYuCN9M -O data/raw/CASIA2.0_revised_corrected.zip
# CASIA v1.0 (+ masks), namtpham/casia1groundtruth (Google Drive mirror)
[ -f data/raw/CASIA1.zip ] || "$PY" -m gdown 14f3jU2VsxTYopgSE1Vvv4hMlFvpAKHUY -O data/raw/CASIA1.zip
fetch "https://github.com/namtpham/casia1groundtruth/raw/master/CASIA%201.0%20groundtruth.zip" \
      data/raw/CASIA1_groundtruth.zip 941027
# Columbia uncompressed splicing (Kaggle mirror of the official release; needs a Kaggle API token)
[ -f data/raw/columbia.zip ] || kaggle datasets download shriya0/columbia -p data/raw
echo "downloads done (COVERAGE is manual, see README)"
