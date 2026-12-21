"""Pixel-level localisation metrics, computed per image and averaged over images.

F1 and IoU follow IMDLBenCo's PixelF1/PixelIOU "origin" mode (per-image confusion matrix at
threshold 0.5, then the mean over images), which is how MAMQ-Net reports its numbers.
AUC is the per-image pixel ROC-AUC, computed exactly over 1001 score bins, then averaged.
"""
import torch

EPS = 1e-8


def batch_metrics(prob: torch.Tensor, gt: torch.Tensor, thr: float = 0.5, bins: int = 1001):
    """prob, gt: (B, 1, H, W). Returns dict of per-image tensors (B,)."""
    prob, gt = prob.float().flatten(1), (gt.float().flatten(1) > 0.5).float()
    pred = (prob > thr).float()
    tp, fp, fn = (pred * gt).sum(1), (pred * (1 - gt)).sum(1), ((1 - pred) * gt).sum(1)
    f1 = 2 * tp / (2 * tp + fp + fn + EPS)
    iou = tp / (tp + fp + fn + EPS)
    # exact AUC via score histograms (ties within a bin count half)
    idx = (prob.clamp(0, 1) * (bins - 1)).round().long()
    pos = torch.zeros(prob.shape[0], bins, device=prob.device).scatter_add_(1, idx, gt)
    neg = torch.zeros(prob.shape[0], bins, device=prob.device).scatter_add_(1, idx, 1 - gt)
    neg_below = torch.cumsum(neg, 1) - neg
    npos, nneg = pos.sum(1), neg.sum(1)
    auc = ((pos * (neg_below + 0.5 * neg)).sum(1)) / (npos * nneg).clamp_min(1)
    auc = torch.where((npos > 0) & (nneg > 0), auc, torch.full_like(auc, float("nan")))
    return {"f1": f1, "iou": iou, "auc": auc}
