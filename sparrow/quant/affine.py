"""Affine quantisation: x_q = clip(round(x / s + z), qmin, qmax), x_hat = s * (x_q - z).

Teaching implementation for Chapter 30. Not a fused kernel.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Affine:
    scale: float
    zero: int
    qmin: int
    qmax: int

    def quantise(self, x: torch.Tensor) -> torch.Tensor:
        q = torch.round(x / self.scale + self.zero)
        return q.clamp(self.qmin, self.qmax).to(torch.int32)

    def dequantise(self, q: torch.Tensor) -> torch.Tensor:
        return self.scale * (q.to(torch.float32) - self.zero)


def symmetric_range(qmin: int, qmax: int) -> bool:
    return qmin + qmax == 0 or qmin + qmax == -1  # e.g. -127..127 or -128..127


def from_minmax(lo: float, hi: float, qmin: int = -128, qmax: int = 127, symmetric: bool | None = None) -> Affine:
    """Build an affine map that sends [lo, hi] onto [qmin, qmax].

    If symmetric is True, the scale is set from max(|lo|, |hi|) and the zero-point is 0
    on a signed integer grid that can represent 0 exactly.
    """
    if hi < lo:
        lo, hi = hi, lo
    if math.isclose(hi, lo):
        return Affine(scale=1.0, zero=0, qmin=qmin, qmax=qmax)
    if symmetric is None:
        symmetric = qmin < 0 < qmax
    if symmetric:
        mag = max(abs(lo), abs(hi))
        scale = mag / max(abs(qmin), abs(qmax)) if mag else 1.0
        return Affine(scale=scale or 1.0, zero=0, qmin=qmin, qmax=qmax)
    scale = (hi - lo) / (qmax - qmin)
    zero = int(round(qmin - lo / scale))
    zero = max(qmin, min(qmax, zero))
    return Affine(scale=scale or 1.0, zero=zero, qmin=qmin, qmax=qmax)


def error_report(x: torch.Tensor, aff: Affine) -> dict:
    q = aff.quantise(x)
    x_hat = aff.dequantise(q)
    err = (x.float() - x_hat).abs()
    clipped = ((x / aff.scale + aff.zero) < aff.qmin) | ((x / aff.scale + aff.zero) > aff.qmax)
    return {
        "mse": float((x.float() - x_hat).pow(2).mean()),
        "max_abs": float(err.max()),
        "mean_abs": float(err.mean()),
        "clip_frac": float(clipped.float().mean()),
        "unique_codes": int(q.unique().numel()),
    }
