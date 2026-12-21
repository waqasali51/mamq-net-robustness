"""Pixel-level localisation metrics, computed exactly as the MAMQ-Net authors compute them.

The per-image scores come from IMDLBenCo's own evaluator classes, configured as in the authors'
test.py: PixelF1, PixelIOU and PixelAUC, threshold 0.5, mode "origin". The IMDLBenCo tester then sums
the per-image scores and divides by the number of images, so a dataset score is the plain mean over
images (evaluate.py does the same). Conventions inherited from IMDLBenCo, kept for faithfulness:
an image whose mask has no tampered pixel scores F1 = IoU = 0 and AUC = 0; tied scores are not
specially handled by the AUC (argsort + trapezoid rule).
"""
import torch
from IMDLBenCo.evaluation import PixelAUC, PixelF1, PixelIOU

_F1 = PixelF1(threshold=0.5, mode="origin")
_IOU = PixelIOU(threshold=0.5, mode="origin")
_AUC = PixelAUC(threshold=0.5, mode="origin")


@torch.no_grad()
def batch_metrics(prob: torch.Tensor, gt: torch.Tensor) -> dict[str, torch.Tensor]:
    """prob: sigmoid output (B, 1, H, W); gt: binary mask (B, 1, H, W). Returns per-image tensors (B,)."""
    prob, gt = prob.float(), gt.float()
    return {"f1": _F1.batch_update(prob, gt).float().cpu(),
            "iou": _IOU.batch_update(prob, gt).float().cpu(),
            "auc": _AUC.batch_update(prob, gt).float().cpu()}
