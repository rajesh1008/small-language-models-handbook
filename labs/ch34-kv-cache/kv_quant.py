"""Teaching KV-cache size and scalar / grouped maps for Chapter 34.

Cache layout is K, V with shape [n_layers, n_kv_heads, seq, head_dim], or a
single layer [n_kv_heads, seq, head_dim]. The product the attention block
needs is scores = Q @ K^T and context = attn @ V.

This is not a production paged cache, and it does not invent a
needle-in-a-haystack score.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from sparrow.quant.affine import from_minmax


# SmolLM2-135M, from the official config.json (hidden 576, 9 heads, so head_dim 64).
SMOLLM2_135M = dict(
    name="SmolLM2-135M",
    n_layers=30,
    n_heads=9,
    n_kv_heads=3,
    head_dim=64,
    hidden_size=576,
    max_position_embeddings=8192,
)


def bytes_per_token(
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    bits: int,
    *,
    tensors: int = 2,
) -> int:
    """Bytes of K and V (by default) stored per token, integer arithmetic, no padding."""
    if bits % 8 != 0:
        # packed sub-byte: still exact if bits divides 8 * values, else a ceil of bits.
        values = tensors * n_layers * n_kv_heads * head_dim
        return (values * bits + 7) // 8
    return tensors * n_layers * n_kv_heads * head_dim * (bits // 8)


def cache_bytes(
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    tokens: int,
    bits: int,
    batch: int = 1,
) -> int:
    return bytes_per_token(n_layers, n_kv_heads, head_dim, bits) * tokens * batch


def smollm2_cache_bytes(tokens: int, bits: int, batch: int = 1) -> int:
    m = SMOLLM2_135M
    return cache_bytes(m["n_layers"], m["n_kv_heads"], m["head_dim"], tokens, bits, batch)


def _axis_slices(x: torch.Tensor, axis: int):
    """Yield (index, slice of x along axis). x is 2-d after a flatten of the other axes."""
    x2 = x.moveaxis(axis, 0)
    lead = x2.shape[0]
    rest = x2.reshape(lead, -1)
    return rest


def quantise_along(
    x: torch.Tensor,
    axis: int,
    *,
    qmin: int = -128,
    qmax: int = 127,
    symmetric: bool = True,
) -> tuple[torch.Tensor, list[Affine]]:
    """Independent affine snap along one axis, as in per-channel or per-token maps."""
    moved = x.moveaxis(axis, -1)
    prefix = moved.shape[:-1]
    width = moved.shape[-1]
    flat = moved.reshape(-1, width)
    out = torch.empty_like(flat, dtype=torch.float32)
    affines: list[Affine] = []
    for i in range(flat.shape[0]):
        row = flat[i]
        aff = from_minmax(float(row.min()), float(row.max()), qmin=qmin, qmax=qmax, symmetric=symmetric)
        affines.append(aff)
        out[i] = aff.dequantise(aff.quantise(row))
    restored = out.reshape(*prefix, width).moveaxis(-1, axis)
    return restored, affines


def kivi_style(
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    bits: int = 4,
    symmetric: bool = True,
    residual_tokens: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Teaching KIVI-style snap: K along the channel axis, V along the token axis.

    k, v are [n_kv_heads, seq, head_dim]. The most recent residual_tokens stay
    in float, which is the 'keep a full-precision window' idea, not a kernel.
    """
    qmax = (1 << (bits - 1)) - 1
    qmin = -(1 << (bits - 1))
    if k.ndim != 3 or v.ndim != 3:
        raise ValueError("expected [n_kv_heads, seq, head_dim]")
    seq = k.shape[1]
    keep = min(max(residual_tokens, 0), seq)
    split = seq - keep
    k_q, _ = quantise_along(k[:, :split, :] if split else k[:, :0, :], axis=2, qmin=qmin, qmax=qmax, symmetric=symmetric) if split else (k[:, :0, :], [])
    v_q, _ = quantise_along(v[:, :split, :] if split else v[:, :0, :], axis=1, qmin=qmin, qmax=qmax, symmetric=symmetric) if split else (v[:, :0, :], [])
    if keep:
        k_out = torch.cat([k_q, k[:, split:, :].float()], dim=1)
        v_out = torch.cat([v_q, v[:, split:, :].float()], dim=1)
    else:
        k_out, v_out = k_q, v_q
    return k_out, v_out


def attention_output(q, k, v) -> torch.Tensor:
    """q, k, v: [heads, seq_q or seq_kv, head_dim]. One group, no mask, for a toy."""
    hd = q.shape[-1]
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / (hd ** 0.5)
    attn = torch.softmax(scores, dim=-1)
    return torch.matmul(attn, v.float())


def reconstruction_report(q, k, v, k_hat, v_hat) -> dict:
    y = attention_output(q, k, v)
    y_hat = attention_output(q, k_hat, v_hat)
    return {
        "k_mse": float(((k.float() - k_hat.float()) ** 2).mean()),
        "v_mse": float(((v.float() - v_hat.float()) ** 2).mean()),
        "attn_out_mse": float(((y - y_hat) ** 2).mean()),
        "attn_out_max_abs": float((y - y_hat).abs().max()),
    }
