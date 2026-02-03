import torch
import torch.nn as nn

from mmseg.registry import MODELS


@MODELS.register_module()
class LabelMapLossWrapper(nn.Module):
    """Wrap a base loss and remap labels before computing the loss.

    This is useful when you want to keep 3-class training/evaluation overall,
    but apply a binary supervision to specific auxiliary losses by collapsing
    foreground classes (e.g., {1, 2} -> 1, background 0 stays 0).

    Args:
        base_loss (dict): Config dict for the underlying loss to wrap.
        mapping (dict): Label remapping, e.g., ``{2: 1}``.
        foreground_classes (list[int] | None): If provided, marks these classes
            as foreground (mapped to 1). Background (0) remains 0.
        keep_others (bool): If True, labels not in mapping/foreground_classes
            are kept as-is; otherwise they are mapped to 0 (except ignore).
        ignore_index (int): Label value to ignore.
    """

    def __init__(self,
                 base_loss: dict,
                 mapping: dict = None,
                 foreground_classes: list = None,
                 keep_others: bool = True,
                 ignore_index: int = 255):
        super().__init__()
        self.loss = MODELS.build(base_loss)
        self.mapping = dict(mapping or {})
        self.foreground_classes = list(foreground_classes or [])
        self.keep_others = keep_others
        self.ignore_index = ignore_index
        # Expose underlying loss name when available
        self._loss_name = getattr(self.loss, 'loss_name', 'loss_wrapped')

        # If foreground_classes provided, add to mapping (map to 1)
        for c in self.foreground_classes:
            if c != ignore_index:
                self.mapping[c] = 1

    def _remap(self, target: torch.Tensor) -> torch.Tensor:
        # Ensure tensor on correct device/dtype and preserve ignore index
        if not isinstance(target, torch.Tensor):
            target = torch.as_tensor(target)
        t = target.to(dtype=torch.long)
        device = t.device

        ignore_mask = (t == self.ignore_index)

        if self.mapping:
            # Apply explicit mappings
            for src, dst in self.mapping.items():
                t = torch.where(t == src, torch.as_tensor(dst, device=device, dtype=t.dtype), t)

        if not self.keep_others:
            # Collapse any non-mapped, non-ignore labels to background 0
            known_values = set(self.mapping.values()) | set(self.mapping.keys())
            # Build a mask of labels to keep (excluding ignore)
            keep_mask = torch.zeros_like(t, dtype=torch.bool)
            for v in known_values:
                keep_mask |= (t == v)
            t = torch.where(~keep_mask & ~ignore_mask, torch.as_tensor(0, device=device, dtype=t.dtype), t)

        # Clamp non-ignore to binary {0,1} if any value >1 remains
        t = torch.where((t != self.ignore_index) & (t > 1), torch.ones_like(t), t)

        # Restore ignore_index
        t = torch.where(ignore_mask, torch.as_tensor(self.ignore_index, device=device, dtype=t.dtype), t)
        return t

    def forward(self,
                pred: torch.Tensor,
                target: torch.Tensor,
                weight: torch.Tensor = None,
                avg_factor: int = None,
                reduction_override: str = None,
                ignore_index: int = None,
                **kwargs) -> torch.Tensor:
        # Allow overriding ignore_index per-call
        if ignore_index is None:
            ignore_index = self.ignore_index

        target_mapped = self._remap(target)
        return self.loss(
            pred,
            target_mapped,
            weight=weight,
            avg_factor=avg_factor,
            reduction_override=reduction_override,
            ignore_index=ignore_index,
            **kwargs
        )

    @property
    def loss_name(self):
        return self._loss_name