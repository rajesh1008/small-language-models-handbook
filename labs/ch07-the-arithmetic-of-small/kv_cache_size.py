"""Chapter 7: parameters, weights and KV cache for three small-model shapes.

The shapes are representative of public 2025-2026 small models (approximate,
for teaching); check the config.json of the exact model you deploy.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sparrow.calc.resources import (ModelShape, count_params, gib, kv_cache_bytes,  # noqa: E402
                                    weight_bytes)

SHAPES = [
    ModelShape("1B-class", vocab=128_256, d_model=2048, n_layers=16, n_heads=32, n_kv_heads=8, ffn_hidden=8192),
    ModelShape("4B-class", vocab=151_936, d_model=2560, n_layers=36, n_heads=32, n_kv_heads=8, ffn_hidden=9728),
    ModelShape("9B-class", vocab=151_936, d_model=4096, n_layers=36, n_heads=32, n_kv_heads=8, ffn_hidden=12288, tied=False),
]
print(f"{'model':10}{'params':>9}{'bf16 GiB':>10}{'q4 GiB':>8}{'KV/token KiB':>14}{'KV@32k GiB':>12}")
for m in SHAPES:
    n = count_params(m)["total"]
    kv_tok = kv_cache_bytes(m, 1)
    print(f"{m.name:10}{n / 1e9:8.2f}B{gib(weight_bytes(n, 'bf16')):10.2f}{gib(weight_bytes(n, 'q4')):8.2f}"
          f"{kv_tok / 1024:14.0f}{gib(kv_cache_bytes(m, 32_768)):12.2f}")
