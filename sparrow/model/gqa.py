"""Helpers for comparing attention layouts (Chapter 6). GQA itself lives in attention.py."""


def kv_bytes_per_token(n_layers: int, n_kv_heads: int, head_dim: int, bytes_per_value: float = 2.0) -> float:
    """Two tensors (K and V) per layer, each n_kv_heads * head_dim values."""
    return 2 * n_layers * n_kv_heads * head_dim * bytes_per_value


def mla_bytes_per_token(n_layers: int, latent_dim: int, rope_dim: int, bytes_per_value: float = 2.0) -> float:
    """Multi-head latent attention caches one compressed latent plus a small RoPE key per layer."""
    return n_layers * (latent_dim + rope_dim) * bytes_per_value
