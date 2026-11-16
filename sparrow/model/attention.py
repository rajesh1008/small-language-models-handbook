"""Causal self-attention with optional rotary position embeddings (RoPE)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import SparrowConfig


def rope_tables(head_dim: int, length: int, base: float = 10000.0):
    """Cosine and sine tables of shape (length, head_dim/2)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.outer(torch.arange(length).float(), inv_freq)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate each consecutive pair of features of x (B, H, T, D) by a position-dependent angle."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    T = x.shape[-2]
    c, s = cos[:T], sin[:T]
    out = torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
    return out.flatten(-2)


def attention_weights(q, k, scale: bool = True, causal: bool = True):
    """Return the (B, H, T, T) attention matrix, written out longhand for teaching."""
    scores = q @ k.transpose(-2, -1)
    if scale:
        scores = scores / math.sqrt(q.shape[-1])
    if causal:
        T = q.shape[-2]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=q.device), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    return F.softmax(scores, dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: SparrowConfig):
        super().__init__()
        self.cfg = cfg
        self.n_heads = cfg.n_heads
        self.n_kv = cfg.n_kv_heads or cfg.n_heads
        assert cfg.n_heads % self.n_kv == 0, "n_heads must be a multiple of n_kv_heads"
        hd = cfg.head_dim
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * hd, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, self.n_kv * hd, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, self.n_kv * hd, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * hd, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)
        if cfg.qk_norm:   # per-head RMS norm on q and k bounds attention logits (Chapter 16)
            self.q_gain = nn.Parameter(torch.ones(hd))
            self.k_gain = nn.Parameter(torch.ones(hd))
        if cfg.rope:
            cos, sin = rope_tables(hd, cfg.context_length)
            self.register_buffer("cos", cos, persistent=False)
            self.register_buffer("sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        hd = self.cfg.head_dim
        q = self.q_proj(x).view(B, T, self.n_heads, hd).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv, hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv, hd).transpose(1, 2)
        if self.cfg.qk_norm:
            q = q * q.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt() * self.q_gain
            k = k * k.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt() * self.k_gain
        if self.cfg.rope:
            q, k = apply_rope(q, self.cos, self.sin), apply_rope(k, self.cos, self.sin)
        if self.n_kv != self.n_heads:  # grouped-query attention: share each K/V head
            rep = self.n_heads // self.n_kv
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        w = self.drop(attention_weights(q, k, scale=self.cfg.scale_attention))
        y = (w @ v).transpose(1, 2).contiguous().view(B, T, self.n_heads * hd)
        return self.o_proj(y)
