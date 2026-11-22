"""A teaching BitLinear: weights snapped to {-1, 0, +1}, with a scale.

This is the ternary idea behind BitNet-style layers, not the official
1-bit or 1.58-bit kernel, and it does not invent a Fieldnote task row.
"""
from __future__ import annotations

import torch
from torch import nn


def ternarise(w: torch.Tensor, eps: float = 1e-8) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row absmean scale, then snap to {-1, 0, +1} at a third of the scale."""
    scale = w.float().abs().mean(dim=-1, keepdim=True).clamp(min=eps)
    snapped = (w.float() / scale).round().clamp(-1, 1)
    return snapped, scale


class BitLinear(nn.Module):
    def __init__(self, w: torch.Tensor):
        super().__init__()
        self.weight = nn.Parameter(w.float().detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        snapped, scale = ternarise(self.weight)
        # STE on the snap: forward uses snapped*scale, backward hits self.weight
        w_q = snapped * scale
        w_ste = self.weight + (w_q - self.weight).detach()
        return x.float() @ w_ste.T
