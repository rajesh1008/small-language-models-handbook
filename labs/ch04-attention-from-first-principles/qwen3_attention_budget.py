"""Chapter 4: the attention budget of a real small model, from its config.json alone."""
import json
from pathlib import Path

c = json.loads((Path(__file__).resolve().parents[2] / "data/configs/qwen3-0.6b.json").read_text())
d, L, H, KV, hd = (c["hidden_size"], c["num_hidden_layers"], c["num_attention_heads"],
                   c["num_key_value_heads"], c["head_dim"])
ff, V = c["intermediate_size"], c["vocab_size"]
q, k, v, o = d * H * hd, d * KV * hd, d * KV * hd, H * hd * d
qk_norm = 2 * hd
attn = q + k + v + o + qk_norm
mlp = 3 * d * ff
norms = 2 * d
layer = attn + mlp + norms
total = L * layer + V * d + d
print(f"per layer: q {q:,}  k {k:,}  v {v:,}  o {o:,}  -> attention {attn:,}")
print(f"per layer: MLP {mlp:,}; attention share of layer {attn / layer:.0%}")
print(f"total {total:,} (embedding {V * d:,}, {V * d / total:.0%})")
for n in [1, 1024, 8192, 32768]:
    proj = 2 * attn                       # FLOPs in the four projections, per token
    scores = 4 * H * hd * n               # QK^T and AV against n cached positions
    print(f"context {n:>6,}: attention FLOPs/token/layer {proj + scores:>12,}  (scores share {scores / (proj + scores):.0%})")
