"""Extract the Noiseprint++ extractor from the official TruFor weights for MAMQ-Net's MNFM.

TruFor stores Noiseprint++ under the `dncnn.` prefix. The result is loaded with strict=True
into the same 17-layer network that upstream MNFM builds.

Usage: python scripts/extract_np.py pretrained/TruFor_weights.zip pretrained/np++.pth
"""
import io
import sys
import zipfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party" / "MAMQ-Net" / "MAMQ-Net"))
from modules.MNFM import make_net  # noqa: E402

z = zipfile.ZipFile(sys.argv[1])
ck = torch.load(io.BytesIO(z.read("weights/trufor.pth.tar")), map_location="cpu", weights_only=False)
sd = {k[len("dncnn."):]: v for k, v in ck["state_dict"].items() if k.startswith("dncnn.")}
net = make_net(3, kernels=[3] * 17, features=[64] * 16 + [1], bns=[False] + [True] * 15 + [False],
               acts=["relu"] * 16 + ["linear"], dilats=[1] * 17, bn_momentum=0.1, padding=1)
net.load_state_dict(sd, strict=True)
torch.save(sd, sys.argv[2])
print(f"extracted {len(sd)} tensors; strict load OK -> {sys.argv[2]}")
