"""Range estimators and a teaching SmoothQuant for Chapter 32.

These helpers pick (lo, hi) or a symmetric mag for the Chapter 30 affine map.
They are not a fused PTQ stack, and they do not invent a Fieldnote task row.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .affine import Affine, from_minmax, error_report


@dataclass(frozen=True)
class Range:
    lo: float
    hi: float
    rule: str

    def affine(self, *, qmin: int = -128, qmax: int = 127, symmetric: bool | None = None) -> Affine:
        return from_minmax(self.lo, self.hi, qmin=qmin, qmax=qmax, symmetric=symmetric)


def absmax_range(x: torch.Tensor, *, symmetric: bool = True) -> Range:
    if symmetric:
        mag = float(x.abs().max())
        return Range(-mag, mag, "absmax_symmetric")
    return Range(float(x.min()), float(x.max()), "absmax_asymmetric")


def percentile_range(x: torch.Tensor, p: float = 99.9, *, symmetric: bool = True) -> Range:
    """p is a percentile of |x| if symmetric, else a two-sided (100-p, p) pair."""
    xf = x.float().reshape(-1)
    if symmetric:
        mag = float(torch.quantile(xf.abs(), p / 100.0))
        return Range(-mag, mag, f"percentile_{p}_symmetric")
    lo = float(torch.quantile(xf, (100.0 - p) / 100.0))
    hi = float(torch.quantile(xf, p / 100.0))
    return Range(lo, hi, f"percentile_{p}_asymmetric")


def mse_search_range(
    x: torch.Tensor,
    candidates: list[float] | None = None,
    *,
    symmetric: bool = True,
    qmin: int = -128,
    qmax: int = 127,
) -> tuple[Range, list[dict]]:
    """Search a small grid of percentile cutoffs; pick the lowest reconstruction MSE."""
    if candidates is None:
        candidates = [99.0, 99.5, 99.9, 99.99, 100.0]
    rows = []
    best: tuple[Range, float] | None = None
    for p in candidates:
        rng = absmax_range(x, symmetric=symmetric) if p >= 100 else percentile_range(x, p, symmetric=symmetric)
        aff = rng.affine(qmin=qmin, qmax=qmax, symmetric=symmetric)
        r = error_report(x, aff)
        rows.append({"p": p, "rule": rng.rule, "lo": rng.lo, "hi": rng.hi, **r})
        if best is None or r["mse"] < best[1]:
            best = (rng, r["mse"])
    assert best is not None
    return best[0], rows


def report_on(x: torch.Tensor, rng: Range, *, symmetric: bool | None = None) -> dict:
    aff = rng.affine(symmetric=symmetric)
    out = error_report(x, aff)
    out.update({"lo": rng.lo, "hi": rng.hi, "rule": rng.rule, "scale": aff.scale, "zero": aff.zero})
    return out


def smooth_channels(x: torch.Tensor, w: torch.Tensor, alpha: float = 0.5, eps: float = 1e-8) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Teaching SmoothQuant: x' = x / s, W' = W * s, s_k = (amax(x_k)^alpha) / (amax(W_k)^(1-alpha)).

    x is [batch, in], W is [out, in]. The float product is unchanged up to rounding of s.
    """
    if x.ndim != 2 or w.ndim != 2 or x.shape[1] != w.shape[1]:
        raise ValueError("expected x [batch, in] and W [out, in]")
    a_x = x.abs().amax(dim=0).clamp_min(eps)
    a_w = w.abs().amax(dim=0).clamp_min(eps)
    s = (a_x.pow(alpha) / a_w.pow(1.0 - alpha)).clamp_min(eps)
    return x / s, w * s, s
