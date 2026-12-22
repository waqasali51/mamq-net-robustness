"""MAMQ-Net wrapper: the unmodified upstream model plus the hooks the variants need.

- Loads the upstream `MAMQ` class from third_party/ unchanged and checks that both MiT-B3
  encoders really received the ImageNet weights (upstream loads with strict=False).
- Forward hooks capture the multi-level tamper-aware query embeddings Q1..Q4 (outputs of
  MFAM1..4) for the consistency loss, and the edge logits (ESM output) so the loss can be
  computed in fp32 outside autocast (upstream sums ~1M pixels inside autocast).
- Variant D adds DQT-FiLM: an MLP maps the 129-d JPEG quantisation-table descriptor to
  per-channel scale/shift for the fused noise view (MNFM output, 3 ch) and the noise-branch
  features after each DFCM stage (64/128/320/512 ch). The last layer is zero-initialised,
  so D starts exactly as the baseline model.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import REPO_ROOT  # noqa: E402

UPSTREAM = REPO_ROOT / "third_party" / "MAMQ-Net" / "MAMQ-Net"
if str(UPSTREAM) not in sys.path:
    sys.path.insert(0, str(UPSTREAM))

from mymodel import MAMQ  # noqa: E402  (upstream, unmodified)

from .degrade import QT_DIM  # noqa: E402

NOISE_CHANNELS = [3, 64, 128, 320, 512]  # MNFM output, then noise features of stages 1-4


def dice_loss(pred, gt, smooth=1.0):
    """Same formula as upstream MAMQ._dice_loss (batch-global soft dice), evaluated in fp32."""
    pred, gt = pred.float().reshape(-1), gt.float().reshape(-1)
    inter = (pred * gt).sum()
    return 1.0 - (2.0 * inter + smooth) / (gt.square().sum() + pred.square().sum() + smooth)


class DQTFiLM(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(QT_DIM, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.head = nn.Linear(hidden, 2 * sum(NOISE_CHANNELS))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, qt):
        gb = self.head(self.body(qt))
        out, i = [], 0
        for c in NOISE_CHANNELS:
            g, b = gb[:, i:i + c], gb[:, i + c:i + 2 * c]
            out.append((g[:, :, None, None], b[:, :, None, None]))
            i += 2 * c
        return out


def _build_without_pretrained():
    """Upstream MAMQ with its two weight-loading steps (MiT encoders, NoisePrint++) switched off."""
    import mymodel
    real_mnfm, real_load = mymodel.MNFM, MAMQ.load_weight

    def mnfm_no_weights(*args, **kwargs):
        kwargs["noiseprint_path"] = None
        return real_mnfm(*args, **kwargs)

    mymodel.MNFM, MAMQ.load_weight = mnfm_no_weights, lambda self: None
    try:
        return MAMQ(input_size=512, rbk_path=None, nbk_path=None)
    finally:
        mymodel.MNFM, MAMQ.load_weight = real_mnfm, real_load


class MAMQX(nn.Module):
    def __init__(self, mit_path="pretrained/mit_b3.pth", np_path="pretrained/np++.pth", dqt_film=False,
                 pretrained=True):
        """pretrained=False builds the architecture without reading the ImageNet / NoisePrint++ files
        (for loading a trained checkpoint, e.g. in the demo); training always uses pretrained=True."""
        super().__init__()
        if pretrained:
            # upstream hard-codes "./pretrained/np++.pth" relative to the working directory
            assert Path(np_path).resolve() == (Path.cwd() / "pretrained" / "np++.pth").resolve(), \
                "run from the repository root so upstream finds ./pretrained/np++.pth"
            self.net = MAMQ(input_size=512, rbk_path=mit_path, nbk_path=mit_path)
            self._check_backbones(mit_path)
        else:
            self.net = _build_without_pretrained()
        self._cache = {}
        for i in range(1, 5):
            getattr(self.net, f"mfam{i}").register_forward_hook(self._save(f"q{i}"))
        self.net.ESM.register_forward_hook(self._save("edge_logits"))
        self.film = None
        if dqt_film:
            self.film = DQTFiLM()
            self.net.mnfm.register_forward_hook(self._film_hook(0))
            for i in range(1, 5):
                getattr(self.net, f"fcfm{i}").register_forward_hook(self._film_hook(i))

    # -- weight check ---------------------------------------------------------------------
    def _check_backbones(self, mit_path):
        ref = torch.load(mit_path, map_location="cpu", weights_only=True)
        for enc in (self.net.gae, self.net.lae):
            sd = enc.state_dict()
            bad = [k for k, v in ref.items() if k not in sd or not torch.equal(sd[k].cpu(), v)]
            assert not bad, f"backbone weights not loaded: {bad[:3]}"

    # -- hooks ----------------------------------------------------------------------------
    def _save(self, key):
        def hook(_m, _inp, out):
            self._cache[key] = out
        return hook

    def _film_hook(self, level):
        def hook(_m, _inp, out):
            gamma, beta = self._film[level]
            if level == 0:  # MNFM returns the fused noise view
                return out * (1 + gamma) + beta
            f_rgb, f_noise = out  # DFCM returns (rgb, noise)
            return f_rgb, f_noise * (1 + gamma) + beta
        return hook

    # -- forward --------------------------------------------------------------------------
    def forward(self, image, mask, edge_mask, qt=None):
        """Returns dict with probabilities, fp32 losses (seg/edge as upstream), and Q1..Q4."""
        self._cache = {}
        if self.film is not None:
            self._film = self.film(qt.to(image.dtype) if qt is not None else
                                   torch.zeros(image.shape[0], QT_DIM, device=image.device))
        out = self.net(image, mask, edge_mask)
        H, W = image.shape[-2:]
        edge_prob = torch.sigmoid(F.interpolate(self._cache["edge_logits"].float(), size=(H, W),
                                                mode="bilinear", align_corners=True))
        pred = out["pred_mask"].float()
        seg_l, edge_l = dice_loss(pred, mask), dice_loss(edge_prob, edge_mask)
        return {"pred": pred, "loss": 0.2 * seg_l + 0.8 * edge_l, "seg_loss": seg_l, "edge_loss": edge_l,
                "queries": [self._cache[f"q{i}"] for i in range(1, 5)]}


class QueryCentering(nn.Module):
    """Running mean of the clean-view query embeddings per level (stop-gradient EMA, as in DINO's centering).

    The MFAM query embeddings are dominated by a component shared by every image: on the trained baseline,
    queries of two *different* images have cosine 0.96-0.9997, higher than a clean and a heavily degraded
    view of the *same* image (0.95-0.9995; scripts/diagnose_queries.py). A raw cosine loss is therefore
    near zero from the start and can be minimised by making the queries ignore the image. Subtracting this
    shared component leaves the image-specific part, on which the two views agree only at cosine ~0.2.
    """

    def __init__(self, dims=(64, 128, 320, 512), n_queries=16, momentum=0.99):
        super().__init__()
        self.momentum = momentum
        for i, c in enumerate(dims, 1):
            self.register_buffer(f"mu{i}", torch.zeros(n_queries, c))
        self.register_buffer("initialised", torch.zeros((), dtype=torch.bool))

    @torch.no_grad()
    def update(self, q_clean):
        for i, q in enumerate(q_clean, 1):
            mu, bm = getattr(self, f"mu{i}"), q.detach().float().mean(0)
            mu.copy_(self.momentum * mu + (1 - self.momentum) * bm if self.initialised else bm)
        self.initialised.fill_(True)

    def center(self, qs):
        return [q.float() - getattr(self, f"mu{i}") for i, q in enumerate(qs, 1)]


def query_consistency(q_heavy, q_clean, centering="batch"):
    """Mean (1 - cosine) between heavy-view and stop-gradient clean-view query embeddings, over Q1..Q4.

    The MFAM queries are dominated by a component shared by every image (scripts/diagnose_queries.py), so
    the cosine is taken on centred embeddings:
      "batch"  subtract the mean over the current paired mini-batch (both views of every image, stop-gradient).
               The reference moves with the network, so the loss can only be lowered by making the
               image-specific parts of the two views agree. Used by C and D.
      QueryCentering  subtract a running (EMA) mean of clean-view queries. Abandoned: the network learns to
               let the query mean drift, the EMA lags, and the lag is a direction shared by both views, so
               the loss falls to ~0.01 while the image-specific part shrinks ~60x (run
               _C_consistency_emacentre_collapsed).
      None     raw cosine, as first specified (near zero from the start).
    A floor of 1% of the raw query norm in the cosine denominator keeps the gradient bounded if the
    centred vectors become very small.
    """
    losses = []
    for i, (h, c) in enumerate(zip(q_heavy, q_clean), 1):
        h, c = h.float(), c.detach().float()
        floor = 1e-2 * c.norm(dim=-1).mean()
        if centering == "batch":
            mu = torch.cat([h.detach(), c]).mean(0, keepdim=True)
            h, c = h - mu, c - mu
        elif isinstance(centering, QueryCentering):
            if not bool(centering.initialised):
                centering.update(q_clean)
            h, c = h - getattr(centering, f"mu{i}"), c - getattr(centering, f"mu{i}")
        cos = (h * c).sum(-1) / (h.norm(dim=-1).clamp_min(floor) * c.norm(dim=-1).clamp_min(floor))
        losses.append(1 - cos.mean())
    return torch.stack(losses).mean()


@torch.no_grad()
def query_spread(qs):
    """Collapse monitor: mean norm of the batch-centred queries relative to their raw norm, over Q1..Q4.
    ~0.16 (Q1) to ~0.02 (Q4) on the baseline; values falling towards 0 mean the queries ignore the image."""
    return torch.stack([((q - q.mean(0, keepdim=True)).norm(dim=-1) / q.norm(dim=-1)).mean()
                        for q in (t.float() for t in qs)]).mean()
