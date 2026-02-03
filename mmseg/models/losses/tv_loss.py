import torch
import torch.nn as nn
import torch.nn.functional as F

from mmseg.registry import MODELS


@MODELS.register_module()
class TVLoss(nn.Module):
    """Total Variation loss for segmentation logits.

    Computes anisotropic TV on the difference between prediction probability
    map and the binary ground truth. This encourages smooth, piecewise-constant
    predictions while respecting the labels.

    Args:
        loss_weight (float): Weight of the loss. Defaults to 1.0.
        reduction (str): Reduction method, one of 'none', 'mean', 'sum'.
            Defaults to 'mean'.
        loss_name (str): Name of the loss item. Defaults to 'loss_tv'.
    """

    def __init__(self,
                 loss_weight: float = 1.0,
                 reduction: str = 'mean',
                 loss_name: str = 'loss_tv'):
        super().__init__()
        assert reduction in ('none', 'mean', 'sum')
        self.loss_weight = loss_weight
        self.reduction = reduction
        self._loss_name = loss_name

    def forward(self,
                pred: torch.Tensor,
                target: torch.Tensor,
                weight: torch.Tensor = None,
                avg_factor: int = None,
                reduction_override: str = None,
                ignore_index: int = 255,
                **kwargs) -> torch.Tensor:
        assert pred.dim() == 4, 'pred must be (N, C, H, W)'
        if pred.size(1) == 1:
            prob = pred.sigmoid().squeeze(1)
        else:
            prob = F.softmax(pred, dim=1)[:, 1, :, :]

        valid_mask = (target != ignore_index).float()
        target_float = torch.where(target == ignore_index,
                                   torch.zeros_like(target, dtype=torch.float32),
                                   target.float())

        diff = prob - target_float
        dx = torch.abs(diff[:, :, 1:] - diff[:, :, :-1])
        dy = torch.abs(diff[:, 1:, :] - diff[:, :-1, :])

        vx = valid_mask[:, :, 1:] * valid_mask[:, :, :-1]
        vy = valid_mask[:, 1:, :] * valid_mask[:, :-1, :]

        # If pixel sampler provides per-pixel weights, integrate them
        if weight is not None:
            if weight.shape != valid_mask.shape and weight.size(0) == valid_mask.size(0):
                # reshape (N,) to (N,1,1) or broadcastable if needed
                weight = weight.view(weight.size(0), 1, 1)
            # pairwise weights for horizontal/vertical differences
            wx = weight[:, :, 1:] * weight[:, :, :-1]
            wy = weight[:, 1:, :] * weight[:, :-1, :]
            vx = vx * wx
            vy = vy * wy

        tv = (dx * vx).sum() + (dy * vy).sum()

        # allow overriding reduction
        reduction = reduction_override if reduction_override is not None else self.reduction

        if reduction == 'mean':
            denom = vx.sum() + vy.sum()
            tv = tv / (denom.clamp_min(1.0))
        elif reduction == 'none':
            n = pred.size(0)
            tv_x = dx.view(n, -1).sum(dim=1)
            tv_y = dy.view(n, -1).sum(dim=1)
            vx_b = vx.view(n, -1).sum(dim=1)
            vy_b = vy.view(n, -1).sum(dim=1)
            tv = (tv_x + tv_y) / (vx_b + vy_b).clamp_min(1.0)

        return self.loss_weight * tv

    @property
    def loss_name(self):
        return self._loss_name