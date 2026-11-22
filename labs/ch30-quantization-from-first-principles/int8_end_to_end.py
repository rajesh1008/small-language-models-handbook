"""Quantise a linear layer with the Chapter 30 affine map, then multiply.

Three paths, all on CPU, all teaching:
  dequant  — dequantise W (and optionally x) to float32, then matmul
  int      — integer matmul of (q_w - z_w) and (q_x - z_x), then one scale
  mixed    — a toy LLM.int8: a few high-magnitude columns of W stay in float32

This is not a fused kernel and not bitsandbytes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sparrow.quant.affine import from_minmax


def affine_for(t: torch.Tensor, symmetric: bool) -> "object":
    return from_minmax(float(t.min()), float(t.max()), symmetric=symmetric)


def linear_dequant(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None, sym_w: bool, sym_x: bool):
    aw, ax = affine_for(w, sym_w), affine_for(x, sym_x)
    w_hat = aw.dequantise(aw.quantise(w))
    x_hat = ax.dequantise(ax.quantise(x))
    y = x_hat @ w_hat.T
    if b is not None:
        y = y + b
    return y, aw, ax


def linear_int(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None, sym_w: bool, sym_x: bool):
    aw, ax = affine_for(w, sym_w), affine_for(x, sym_x)
    qw, qx = aw.quantise(w), ax.quantise(x)
    # y ≈ (s_x * s_w) * (q_x - z_x) @ (q_w - z_w)^T
    y = (ax.scale * aw.scale) * ((qx.to(torch.float32) - ax.zero) @ (qw.to(torch.float32) - aw.zero).T)
    if b is not None:
        y = y + b
    return y, aw, ax


def linear_mixed(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None, threshold: float = 6.0):
    """Toy mixed INT8: columns of W whose absmax exceeds `threshold` stay in float.

    Follows the LLM.int8 *idea* (Dettmers et al., 2022, arXiv:2208.07339), not the library.
    Here 'column' is the input-feature axis, W shape [out, in].
    """
    # Use a symmetric INT8 map on the non-outlier part only, after isolating columns.
    col_max = w.abs().amax(dim=0)
    outlier = col_max > threshold
    y = torch.zeros(x.shape[0], w.shape[0], dtype=torch.float32)
    if outlier.any():
        y = y + x[:, outlier].float() @ w[:, outlier].float().T
    keep = ~outlier
    if keep.any():
        w_k, x_k = w[:, keep], x[:, keep]
        y_k, _, _ = linear_int(x_k, w_k, None, True, True)
        y = y + y_k
    if b is not None:
        y = y + b
    return y, int(outlier.sum()), int(w.shape[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--din", type=int, default=64)
    ap.add_argument("--dout", type=int, default=32)
    ap.add_argument("--outlier-n", type=int, default=3, dest="outlier_n")
    ap.add_argument("--outlier-mag", type=float, default=12.0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    g = torch.Generator().manual_seed(args.seed)
    w = torch.randn(args.dout, args.din, generator=g) * 0.05
    # plant high-magnitude columns, the LLM.int8 situation
    if args.outlier_n:
        w[:, : args.outlier_n] = args.outlier_mag * torch.randn(args.dout, args.outlier_n, generator=g)
    x = torch.randn(args.batch, args.din, generator=g)
    b = torch.zeros(args.dout)
    y_ref = x @ w.T + b
    y_dq, _, _ = linear_dequant(x, w, b, True, True)
    y_int, _, _ = linear_int(x, w, b, True, True)
    y_mix, n_out, n_in = linear_mixed(x, w, b, threshold=6.0)

    def mse(a, b):
        return float((a - b).pow(2).mean())

    report = {
        "seed": args.seed,
        "shape_w": list(w.shape),
        "planted_outlier_cols": args.outlier_n,
        "mse_dequant": mse(y_dq, y_ref),
        "mse_int": mse(y_int, y_ref),
        "mse_mixed": mse(y_mix, y_ref),
        "mixed_outlier_cols_detected": n_out,
        "mixed_cols": n_in,
        "max_abs_ref": float(y_ref.abs().max()),
        "note": "synthetic; not a Fieldnote quality row",
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
