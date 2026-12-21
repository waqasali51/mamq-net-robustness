"""Convert the OpenMMLab MiT-B3 ImageNet checkpoint to the NVlabs SegFormer key layout used by MAMQ-Net.

MAMQ-Net loads backbone weights with strict=False, so a checkpoint in the wrong layout would load
nothing and give no error. This script remaps the keys and then loads the result with strict=True
into the upstream `mit_b3` class to prove that every tensor matches.

Usage: python scripts/convert_mit.py pretrained/mit_b3_mmseg.pth pretrained/mit_b3.pth
"""
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party" / "MAMQ-Net" / "MAMQ-Net"))


def convert(src: dict) -> dict:
    out = {}
    for k, v in src.items():
        m = re.match(r"layers\.(\d)\.(\d)\.(.*)", k)
        s, part, rest = int(m.group(1)), int(m.group(2)), m.group(3)
        if part == 0:  # patch embedding
            out[f"patch_embed{s+1}." + rest.replace("projection", "proj")] = v
        elif part == 2:  # stage norm
            out[f"norm{s+1}.{rest}"] = v
        else:  # transformer blocks
            b, r = rest.split(".", 1)
            p = f"block{s+1}.{b}."
            if r.startswith("attn.attn.in_proj_"):
                kind = r.rsplit("_", 1)[1]  # weight | bias
                c = v.shape[0] // 3
                out[p + f"attn.q.{kind}"] = v[:c]
                out[p + f"attn.kv.{kind}"] = v[c:]
            elif r.startswith("attn.attn.out_proj."):
                out[p + "attn.proj." + r.rsplit(".", 1)[1]] = v
            elif r.startswith("attn."):  # attn.sr / attn.norm
                out[p + r] = v
            elif r.startswith("ffn.layers."):
                idx, kind = r.split(".")[2], r.split(".")[3]
                name = {"0": "mlp.fc1", "1": "mlp.dwconv.dwconv", "4": "mlp.fc2"}[idx]
                if name != "mlp.dwconv.dwconv" and kind == "weight":
                    v = v.flatten(1)  # 1x1 conv -> linear
                out[p + f"{name}.{kind}"] = v
            else:  # norm1 / norm2
                out[p + r] = v
    return out


if __name__ == "__main__":
    from modules.backbone.segformer import mit_b3

    src = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
    src = src.get("state_dict", src)
    dst = convert(src)
    model = mit_b3()
    target = {k for k in model.state_dict() if not k.startswith("head.")}
    missing, extra = target - dst.keys(), dst.keys() - target
    assert not missing and not extra, f"missing={sorted(missing)[:5]} extra={sorted(extra)[:5]}"
    # strict load (ignoring the unused ImageNet classifier head)
    model.load_state_dict({**{k: v for k, v in model.state_dict().items() if k.startswith("head.")}, **dst}, strict=True)
    torch.save(dst, sys.argv[2])
    print(f"converted {len(src)} -> {len(dst)} tensors; strict load OK -> {sys.argv[2]}")
