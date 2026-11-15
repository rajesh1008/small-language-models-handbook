"""Chapter 7: when does attention, not the weights, dominate a token's arithmetic and bytes?

Qwen3-0.6B shape from data/configs/qwen3-0.6b.json. Per generated token at context length n:
  weight FLOPs   = 2 * params                      (every weight multiplies once)
  attention FLOPs = 4 * layers * q_heads * head_dim * n   (QK^T and AV)
  weight bytes   = params * bytes_per_weight
  cache bytes    = 2 * layers * kv_heads * head_dim * n * bytes_per_value
"""
import json
from pathlib import Path

cfg = json.loads((Path(__file__).resolve().parents[2] / "data/configs/qwen3-0.6b.json").read_text())
L, H, KV = cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
hd = cfg.get("head_dim", 128)
P = 596_049_920

w_flops = 2 * P
print(f"layers {L}, query heads {H}, KV heads {KV}, head_dim {hd}")
print(f"{'context':>8} {'attn share of FLOPs':>20} {'cache share of bytes (q8 weights, f16 KV)':>43}")
for n in [512, 2048, 8192, 32768]:
    a_flops = 4 * L * H * hd * n
    w_bytes = P * 1.0625            # Q8_0: 8.5 bits per weight
    c_bytes = 2 * L * KV * hd * n * 2
    print(f"{n:>8,} {a_flops / (a_flops + w_flops):>19.0%} {c_bytes / (c_bytes + w_bytes):>43.0%}")
print(f"attention FLOPs equal weight FLOPs at n = {w_flops / (4 * L * H * hd):,.0f} tokens")
print(f"cache bytes equal weight bytes at n = {P * 1.0625 / (2 * L * KV * hd * 2):,.0f} tokens")
