"""Fake quantisation and a straight-through estimator for Chapter 35.

The forward path snaps to a grid and dequantises; the backward path treats
the snap as the identity, which is the usual STE. This is not a fused QAT
stack, and it does not invent a Fieldnote task row.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .affine import Affine, from_minmax


class StraightThroughSnap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, zero, qmin, qmax):
        q = torch.round(x / scale + zero).clamp(qmin, qmax)
        return scale * (q - zero)

    @staticmethod
    def backward(ctx, grad_output):
        # STE: pass the gradient through as if the snap were the identity.
        return grad_output, None, None, None, None


def fake_quant(x: torch.Tensor, aff: Affine) -> torch.Tensor:
    return StraightThroughSnap.apply(
        x, torch.tensor(aff.scale, dtype=x.dtype, device=x.device),
        torch.tensor(float(aff.zero), dtype=x.dtype, device=x.device),
        aff.qmin, aff.qmax,
    )


def affine_from_tensor(x: torch.Tensor, qmin=-8, qmax=7, symmetric=True) -> Affine:
    return from_minmax(float(x.detach().min()), float(x.detach().max()), qmin=qmin, qmax=qmax, symmetric=symmetric)


@dataclass
class QatReport:
    ptq_mse: float
    qat_mse: float
    steps: int
    lr: float
    warmup_steps: int
    qmin: int
    qmax: int


class FakeQuantLinear(nn.Module):
    """y = x @ W_q.T with STE on W, optionally after a scale-warmup in float."""

    def __init__(self, w: torch.Tensor, qmin=-8, qmax=7, symmetric=True):
        super().__init__()
        self.weight = nn.Parameter(w.float().detach().clone())
        self.qmin = qmin
        self.qmax = qmax
        self.symmetric = symmetric

    def snapped_weight(self) -> torch.Tensor:
        aff = affine_from_tensor(self.weight, self.qmin, self.qmax, self.symmetric)
        return fake_quant(self.weight, aff)

    def forward(self, x: torch.Tensor, use_snap: bool = True) -> torch.Tensor:
        w = self.snapped_weight() if use_snap else self.weight
        return x.float() @ w.T


def train_fake_quant_linear(
    w_true: torch.Tensor,
    x: torch.Tensor,
    *,
    steps: int = 300,
    lr: float = 3e-4,
    warmup_steps: int = 0,
    warmup_qmin: int | None = None,
    warmup_qmax: int | None = None,
    qmin: int = -4,
    qmax: int = 3,
    seed: int = 0,
) -> tuple[FakeQuantLinear, QatReport]:
    """Fit W so that a *frozen* snap of W stays close to W_true @ X.

    The scale is taken from W_true and held fixed, which is the simple teaching
    QAT. If warmup_steps > 0, the first steps snap on a wider grid
    (warmup_qmin/qmax, default 8-bit), then the target grid is used.
    A learning rate that is too large can finish *worse* than PTQ; that is
    a result, not a bug in the helper.
    """
    torch.manual_seed(seed)
    layer = FakeQuantLinear(w_true, qmin=qmin, qmax=qmax)
    aff_target = affine_from_tensor(w_true, qmin, qmax, True)
    wqmin, wqmax = (warmup_qmin, warmup_qmax) if warmup_steps else (qmin, qmax)
    if warmup_steps and (warmup_qmin is None or warmup_qmax is None):
        wqmin, wqmax = -128, 127
    aff_warm = affine_from_tensor(w_true, wqmin, wqmax, True)
    opt = torch.optim.Adam(layer.parameters(), lr=lr)
    y = x.float() @ w_true.float().T
    for step in range(steps):
        aff = aff_warm if step < warmup_steps else aff_target
        wq = fake_quant(layer.weight, aff)
        pred = x.float() @ wq.T
        loss = ((pred - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        ptq_w = fake_quant(w_true.float(), aff_target)
        ptq_mse = float(((x.float() @ ptq_w.T - y) ** 2).mean())
        qat_w = fake_quant(layer.weight, aff_target)
        qat_mse = float(((x.float() @ qat_w.T - y) ** 2).mean())
    return layer, QatReport(ptq_mse, qat_mse, steps, lr, warmup_steps, qmin, qmax)
