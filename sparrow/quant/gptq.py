"""A teaching GPTQ for Chapter 33.

This is the Hessian-aware column update from Frantar et al. (2022), written
for a single linear weight W of shape [out, in], with calibration activations
X of shape [n, in]. The product the map should preserve is y = X @ W.T.

It is not a packed GPU kernel, not AutoGPTQ, and it does not invent a
Fieldnote complete-record rate.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .affine import Affine, from_minmax


@dataclass(frozen=True)
class GptqResult:
    weight: torch.Tensor
    scales: torch.Tensor
    zeros: torch.Tensor
    group_size: int
    qmin: int
    qmax: int
    damp: float
    output_mse_cal: float
    rtn_output_mse_cal: float


def hessian(x: torch.Tensor, damp: float = 0.01) -> torch.Tensor:
    """H = X^T X, damped on the diagonal by damp * mean(diag).

    x is [n, in]. A tiny damp keeps a rank-deficient set invertible.
    """
    if x.ndim != 2:
        raise ValueError("expected x [n, in]")
    xt = x.float()
    h = xt.T @ xt
    diag = torch.diag(h)
    mean_diag = float(diag.mean().clamp(min=1e-8))
    h = h.clone()
    h.diagonal().add_(damp * mean_diag)
    return h


def _group_affine(col_group: torch.Tensor, qmin: int, qmax: int, symmetric: bool) -> Affine:
    lo = float(col_group.min())
    hi = float(col_group.max())
    return from_minmax(lo, hi, qmin=qmin, qmax=qmax, symmetric=symmetric)


def rtn_weight(
    w: torch.Tensor,
    group_size: int | None = None,
    *,
    qmin: int = -128,
    qmax: int = 127,
    symmetric: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Round-to-nearest at a column-group grain. Returns (Wq, scales, zeros)."""
    if w.ndim != 2:
        raise ValueError("expected W [out, in]")
    out, inn = w.shape
    g = inn if group_size is None else int(group_size)
    if inn % g != 0:
        raise ValueError(f"in_features {inn} is not divisible by group_size {g}")
    wq = torch.empty_like(w, dtype=torch.float32)
    n_groups = inn // g
    scales = torch.empty(out, n_groups, dtype=torch.float32)
    zeros = torch.empty(out, n_groups, dtype=torch.float32)
    wf = w.float()
    for j in range(n_groups):
        sl = slice(j * g, (j + 1) * g)
        block = wf[:, sl]
        # per-row scale inside the group (standard weight packing)
        for r in range(out):
            aff = _group_affine(block[r], qmin, qmax, symmetric)
            scales[r, j] = aff.scale
            zeros[r, j] = aff.zero
            wq[r, sl] = aff.dequantise(aff.quantise(block[r]))
    return wq, scales, zeros


def gptq_weight(
    w: torch.Tensor,
    x: torch.Tensor,
    group_size: int | None = None,
    *,
    qmin: int = -128,
    qmax: int = 127,
    symmetric: bool = True,
    damp: float = 0.01,
) -> GptqResult:
    """Quantise columns of W left to right, compensating later columns with H^{-1}.

    w is [out, in], x is [n, in]. Scales are fitted per output row and per
    group of columns, on the *current* (already compensated) weights at the
    start of each group, which is the usual teaching simplification.
    """
    if w.ndim != 2 or x.ndim != 2 or w.shape[1] != x.shape[1]:
        raise ValueError("expected W [out, in] and x [n, in] with matching in")
    wf = w.float().clone()
    out, inn = wf.shape
    g = inn if group_size is None else int(group_size)
    if inn % g != 0:
        raise ValueError(f"in_features {inn} is not divisible by group_size {g}")
    h = hessian(x, damp=damp)
    try:
        hinv = torch.linalg.inv(h)
    except RuntimeError as exc:
        raise RuntimeError("Hessian was not invertible even after damping") from exc

    wq = torch.empty_like(wf)
    n_groups = inn // g
    scales = torch.empty(out, n_groups, dtype=torch.float32)
    zeros = torch.empty(out, n_groups, dtype=torch.float32)
    affines: list[list[Affine]] = [[None] * n_groups for _ in range(out)]  # type: ignore

    # Fit each group's scale on the current row slice before walking its columns.
    for j in range(n_groups):
        sl = slice(j * g, (j + 1) * g)
        for r in range(out):
            aff = _group_affine(wf[r, sl], qmin, qmax, symmetric)
            affines[r][j] = aff
            scales[r, j] = aff.scale
            zeros[r, j] = aff.zero

    for i in range(inn):
        j = i // g
        for r in range(out):
            aff = affines[r][j]
            q = aff.dequantise(aff.quantise(wf[r, i]))
            wq[r, i] = q
            err = wf[r, i] - q
            denom = float(hinv[i, i])
            if abs(denom) < 1e-12:
                continue
            if i + 1 < inn:
                wf[r, i + 1 :] -= err * (hinv[i, i + 1 :] / denom)

    def output_mse(weight: torch.Tensor) -> float:
        y = x.float() @ w.float().T
        yhat = x.float() @ weight.float().T
        return float(((y - yhat) ** 2).mean())

    rtn, _, _ = rtn_weight(w, group_size=g, qmin=qmin, qmax=qmax, symmetric=symmetric)
    return GptqResult(
        weight=wq,
        scales=scales,
        zeros=zeros,
        group_size=g,
        qmin=qmin,
        qmax=qmax,
        damp=damp,
        output_mse_cal=output_mse(wq),
        rtn_output_mse_cal=output_mse(rtn),
    )


def hadamard(n: int, device: torch.device | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Normalised Sylvester Hadamard, n a power of two. H is orthogonal."""
    if n < 1 or n & (n - 1):
        raise ValueError("hadamard size must be a power of two")
    h = torch.ones(1, 1, device=device, dtype=dtype)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / (n ** 0.5)


def rotate_weight_and_acts(
    w: torch.Tensor, x: torch.Tensor, q: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """W' = W @ Q, X' = X @ Q, with Q orthogonal, so X @ W.T == X' @ W'.T."""
    inn = w.shape[1]
    if q is None:
        q = hadamard(inn, device=w.device, dtype=torch.float32)
    if q.shape != (inn, inn):
        raise ValueError("Q must be [in, in]")
    w_rot = w.float() @ q
    x_rot = x.float() @ q
    return w_rot, x_rot, q


def awq_channel_scales(x: torch.Tensor, w: torch.Tensor, alpha: float = 0.5, eps: float = 1e-8) -> torch.Tensor:
    """s_k = amax(|x_k|)^alpha / amax(|W_{:,k}|)^{1-alpha}, as in AWQ's salient-scale search family.

    x is [n, in], W is [out, in]. Weights will be multiplied by s, activations divided.
    """
    if x.ndim != 2 or w.ndim != 2 or x.shape[1] != w.shape[1]:
        raise ValueError("expected x [n, in] and W [out, in]")
    amax_x = x.float().abs().amax(dim=0).clamp(min=eps)
    amax_w = w.float().abs().amax(dim=0).clamp(min=eps)
    return (amax_x ** alpha) / (amax_w ** (1.0 - alpha))


def apply_awq_scales(w: torch.Tensor, x: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """W' = W * s, X' = X / s. The float product is unchanged up to rounding of s."""
    w2 = w.float() * s.reshape(1, -1)
    x2 = x.float() / s.reshape(1, -1)
    return w2, x2


def hqq_fit(
    w: torch.Tensor,
    group_size: int | None = None,
    *,
    qmin: int = -128,
    qmax: int = 127,
    symmetric: bool = False,
    iters: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A tiny, activation-free HQQ-style loop: refit (s, z) to the last rounding.

    This is a teaching stand-in, not the official HQQ solver with half-quadratic
    weights and lp residuals. It exists so the chapter can show a calibration-free
    path that only looks at W.
    """
    if w.ndim != 2:
        raise ValueError("expected W [out, in]")
    wf = w.float()
    out, inn = wf.shape
    g = inn if group_size is None else int(group_size)
    if inn % g != 0:
        raise ValueError(f"in_features {inn} is not divisible by group_size {g}")
    n_groups = inn // g
    scales = torch.empty(out, n_groups, dtype=torch.float32)
    zeros = torch.empty(out, n_groups, dtype=torch.float32)
    wq = torch.empty_like(wf)
    for j in range(n_groups):
        sl = slice(j * g, (j + 1) * g)
        block = wf[:, sl].clone()
        for r in range(out):
            row = block[r]
            aff = _group_affine(row, qmin, qmax, symmetric)
            q = None
            for _ in range(iters):
                q = aff.quantise(row)
                # closed-form scale (and zero, if asymmetric) for fixed codes
                codes = q.float()
                if symmetric or aff.zero == 0:
                    denom = float((codes * codes).sum().clamp(min=1e-12))
                    s = float((row * codes).sum() / denom) or 1e-12
                    aff = Affine(scale=s, zero=0, qmin=qmin, qmax=qmax)
                else:
                    # least squares: row ≈ s * (codes - z) = s*codes + b, b = -s z
                    ones = torch.ones_like(codes)
                    a = torch.stack([codes, ones], dim=1)
                    sol = torch.linalg.lstsq(a, row, driver="gels").solution
                    s = float(sol[0].clamp(min=1e-12))
                    b = float(sol[1])
                    z = int(round(-b / s))
                    z = max(qmin, min(qmax, z))
                    # refit scale at the integer zero
                    shifted = codes - z
                    denom = float((shifted * shifted).sum().clamp(min=1e-12))
                    s = float((row * shifted).sum() / denom) or 1e-12
                    aff = Affine(scale=s, zero=z, qmin=qmin, qmax=qmax)
            assert q is not None
            wq[r, sl] = aff.dequantise(q)
            scales[r, j] = aff.scale
            zeros[r, j] = aff.zero
    return wq, scales, zeros
