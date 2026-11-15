"""Chapter 7: how many concurrent users fit in a memory budget?

Uses Qwen3-0.6B's real shape (data/configs/qwen3-0.6b.json) and the KV-cache formula.
"""
import json
from pathlib import Path

cfg = json.loads((Path(__file__).resolve().parents[2] / "data/configs/qwen3-0.6b.json").read_text())
L, kv, hd = cfg["num_hidden_layers"], cfg["num_key_value_heads"], cfg.get("head_dim", 128)
GiB = 1024 ** 3


def kv_per_token(bytes_per_value):
    return 2 * L * kv * hd * bytes_per_value      # K and V, every layer


weights = 596_049_920 * 2                          # bf16
overhead = 1.0 * GiB                               # runtime, activations, fragmentation (assumed)
for device, mem in [("16 GiB GPU", 16), ("24 GiB GPU", 24), ("8 GiB phone (3 GiB for the app)", 3)]:
    free = mem * GiB - weights - overhead
    print(f"\n{device}: {free / GiB:.2f} GiB left for KV cache")
    print(f"  {'KV dtype':>8} {'reserve per user':>17} {'users @4k reserved':>19} {'users @1.5k paged':>18}")
    for name, b in [("bf16", 2), ("fp8", 1)]:
        per_tok = kv_per_token(b)
        reserved = per_tok * 4096
        paged = per_tok * 1536
        print(f"  {name:>8} {reserved / 2**20:>13.0f} MiB {max(0, free // reserved):>19.0f} {max(0, free // paged):>18.0f}")
