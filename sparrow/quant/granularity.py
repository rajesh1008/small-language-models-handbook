"""Apply the Chapter 30 affine map at several grains: tensor, row, column, block.

Teaching implementation for Chapter 31. Not a packed kernel.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .affine import Affine, from_minmax, error_report


@dataclass(frozen=True)
class GrainResult:
    grain: str
    x_hat: torch.Tensor
    n_scales: int
    report: dict
    # bytes of codes + fp16 scales + int16 zeros (if stored), teaching estimate only
    payload_bytes: int


def _pair(x: torch.Tensor, lo: float, hi: float, symmetric: bool, qmin: int, qmax: int):
    aff = from_minmax(lo, hi, qmin=qmin, qmax=qmax, symmetric=symmetric)
    q = aff.quantise(x)
    return aff, q, aff.dequantise(q)


def per_tensor(x: torch.Tensor, *, symmetric: bool = True, qmin: int = -128, qmax: int = 127) -> GrainResult:
    aff, q, xh = _pair(x, float(x.min()), float(x.max()), symmetric, qmin, qmax)
    return _finish("per_tensor", x, xh, 1, q, store_zero=not symmetric)


def _along_rows(x: torch.Tensor, *, dim: int, name: str, symmetric: bool = True, qmin: int = -128, qmax: int = 127) -> GrainResult:
    """Independent map along `dim` (0 = row, 1 = column for a 2D tensor)."""
    if x.ndim != 2:
        raise ValueError("row/column grains expect a 2D tensor")
    parts, hats, zeros = [], [], 0
    if dim == 0:
        slices = [x[i] for i in range(x.shape[0])]
        def place(i, h, out):
            out[i] = h
    else:
        slices = [x[:, j] for j in range(x.shape[1])]
        def place(j, h, out):
            out[:, j] = h
    out = torch.empty_like(x, dtype=torch.float32)
    n = 0
    qs = []
    for i, sl in enumerate(slices):
        aff, q, h = _pair(sl, float(sl.min()), float(sl.max()), symmetric, qmin, qmax)
        place(i, h, out)
        n += 1
        zeros += 0 if symmetric else 1
        qs.append(q)
    qcat = torch.stack(qs, dim=dim) if qs[0].shape != x.shape else qs[0]
    # q stacked may need care; error_report uses x and x_hat only
    return _finish(name, x, out, n, None, store_zero=not symmetric)


def per_row(x: torch.Tensor, **kw) -> GrainResult:
    return _along_rows(x, dim=0, name="per_row", **kw)


def per_column(x: torch.Tensor, **kw) -> GrainResult:
    return _along_rows(x, dim=1, name="per_column", **kw)


def per_block(x: torch.Tensor, block: int = 32, *, symmetric: bool = True, qmin: int = -128, qmax: int = 127) -> GrainResult:
    """Groups of `block` values in row-major order, each with its own map."""
    flat = x.reshape(-1)
    n = flat.numel()
    hats = torch.empty_like(flat, dtype=torch.float32)
    n_scales = 0
    for i in range(0, n, block):
        sl = flat[i : i + block]
        aff, q, h = _pair(sl, float(sl.min()), float(sl.max()), symmetric, qmin, qmax)
        hats[i : i + block] = h
        n_scales += 1
    xh = hats.reshape(x.shape)
    return _finish(f"block_{block}", x, xh, n_scales, None, store_zero=not symmetric)


def _finish(name: str, x: torch.Tensor, xh: torch.Tensor, n_scales: int, q, *, store_zero: bool) -> GrainResult:
    # rebuild a dummy Affine for error_report if we have a uniform map; else compute directly
    err = (x.float() - xh).abs()
    # clip fraction is not well-defined across many maps; leave n/a as -1 and report mse etc.
    report = {
        "mse": float((x.float() - xh).pow(2).mean()),
        "max_abs": float(err.max()),
        "mean_abs": float(err.mean()),
        "n_scales": n_scales,
    }
    if n_scales == 1:
        # caller already used from_minmax; recompute clip stats with a single map
        aff = from_minmax(float(x.min()), float(x.max()), symmetric=not store_zero)
        report.update({k: error_report(x, aff)[k] for k in ("clip_frac", "unique_codes")})
        report["scale"] = aff.scale
        report["zero"] = aff.zero
    codes = x.numel()  # INT8
    scale_bytes = n_scales * 2  # fp16
    zero_bytes = n_scales * 1 if store_zero else 0
    payload = codes + scale_bytes + zero_bytes
    return GrainResult(name, xh, n_scales, report, payload)


def compare(x: torch.Tensor, block: int = 32, *, symmetric: bool = True) -> dict:
    rows = {}
    for fn, key in (
        (lambda t: per_tensor(t, symmetric=symmetric), "per_tensor"),
        (lambda t: per_row(t, symmetric=symmetric), "per_row"),
        (lambda t: per_column(t, symmetric=symmetric), "per_column"),
        (lambda t: per_block(t, block=block, symmetric=symmetric), f"block_{block}"),
    ):
        if x.ndim != 2 and key in ("per_row", "per_column"):
            continue
        r = fn(x)
        rows[r.grain] = {**r.report, "payload_bytes": r.payload_bytes, "n_scales": r.n_scales}
    rows["numel"] = x.numel()
    rows["shape"] = list(x.shape)
    return rows
