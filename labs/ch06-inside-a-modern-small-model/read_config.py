"""Chapter 6: read a real model's config.json and derive its size and cache cost by hand."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "configs" / "qwen3-0.6b.json"
c = json.loads(path.read_text())

d, L, V = c["hidden_size"], c["num_hidden_layers"], c["vocab_size"]
H, KV = c["num_attention_heads"], c["num_key_value_heads"]
hd = c.get("head_dim", d // H)
ff = c["intermediate_size"]

emb = V * d
attn = d * H * hd + 2 * d * KV * hd + H * hd * d          # q, k, v, o projections (no biases)
qk_norm = 2 * hd if c.get("model_type", "").startswith("qwen3") else 0
mlp = 3 * d * ff                                          # SwiGLU: gate, up, down
norms = 2 * d
layer = attn + qk_norm + mlp + norms
total = emb * (1 if c["tie_word_embeddings"] else 2) + L * layer + d
kv_per_token = 2 * L * KV * hd * 2                        # K and V, bf16

print(f"{path.name}: d={d}, layers={L}, heads={H} (KV {KV}), head_dim={hd}, ffn={ff}, vocab={V:,}")
print(f"attention width H*head_dim = {H * hd} vs hidden {d}")
print(f"embedding        {emb:>13,}  ({emb / total:.1%} of total)")
print(f"per layer        {layer:>13,}  attention {attn:,} | mlp {mlp:,} | norms {norms + qk_norm:,}")
print(f"all layers       {L * layer:>13,}")
print(f"total            {total:>13,}  (tied embeddings: {c['tie_word_embeddings']})")
print(f"KV cache         {kv_per_token:,} bytes/token = {kv_per_token / 1024:.0f} KiB; "
      f"{kv_per_token * 32768 / 2**30:.2f} GiB at 32k tokens")
print(f"max positions    {c['max_position_embeddings']:,}, rope_theta {c['rope_theta']:,}, "
      f"sliding window {c.get('sliding_window')}")
