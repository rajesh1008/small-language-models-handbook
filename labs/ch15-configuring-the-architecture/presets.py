"""Lab 15c: the preset shapes, counted by component from the configuration alone, and checked against
the instantiated model. Also the effect of three advanced options on parameters, FLOPs and the KV cache."""
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sparrow.model.config import PRESETS, flops_per_token, param_count  # noqa: E402
from sparrow.model.gpt import Sparrow  # noqa: E402
from sparrow.model.gqa import kv_bytes_per_token  # noqa: E402

print(f"{'preset':<20}{'total':>12}{'embedding':>11}{'attention':>11}{'mlp':>11}{'emb share':>10}{'checked':>9}")
for name, c in PRESETS.items():
    pc = param_count(c)
    ok = Sparrow(c).num_params() == pc["total"]
    print(f"{name:<20}{pc['total']:>12,}{pc['embedding']:>11,}{pc['attention']:>11,}{pc['mlp']:>11,}"
          f"{pc['embedding'] / pc['total']:>10.1%}{'yes' if ok else 'NO':>9}")

base = PRESETS["sparrow-30m"]
print("\nvariants of sparrow-30m")
print(f"{'variant':<34}{'params':>12}{'train GFLOP/token':>19}{'KV KiB/token (bf16)':>21}")
VARIANTS = [("as shipped (GQA 6:3, tied)", base),
            ("full multi-head attention (6:6)", replace(base, n_kv_heads=None)),
            ("multi-query attention (6:1)", replace(base, n_kv_heads=1, n_heads=6)),
            ("untied output head", replace(base, tie_embeddings=False)),
            ("MoE: 8 experts, top-2", replace(base, mlp="moe", n_experts=8, experts_k=2)),
            ("MoE: 8 experts top-2, half width FFN", replace(base, mlp="moe", n_experts=8, experts_k=2, ffn_mult=4 / 3))]
for name, c in VARIANTS:
    c = c.validate()
    kv = kv_bytes_per_token(c.n_layers, c.n_kv_heads or c.n_heads, c.head_dim) / 1024
    print(f"{name:<34}{param_count(c)['total']:>12,}{flops_per_token(c) / 1e9:>19.3f}{kv:>21.1f}")
