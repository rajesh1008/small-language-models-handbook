"""Chapter 6: parameter and KV-cache cost of attention layouts, measured not asserted."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sparrow.model.config import SparrowConfig  # noqa: E402
from sparrow.model.gpt import Sparrow  # noqa: E402
from sparrow.model.gqa import kv_bytes_per_token, mla_bytes_per_token  # noqa: E402
from sparrow.model.moe import TopKMoE  # noqa: E402

base = dict(vocab_size=512, context_length=128, d_model=256, n_layers=4, n_heads=8)
print(f"{'layout':22}{'params':>10}{'KV bytes/token':>16}")
for name, kv in [("multi-head (8 KV)", None), ("grouped-query (2 KV)", 2), ("multi-query (1 KV)", 1)]:
    cfg = SparrowConfig(**base, n_kv_heads=kv)
    m = Sparrow(cfg)
    x = torch.randint(0, 512, (1, 16))
    assert m(x)[0].shape == (1, 16, 512)
    print(f"{name:22}{m.num_params():>10,}{kv_bytes_per_token(4, kv or 8, cfg.head_dim):>16,.0f}")
print(f"{'latent (MLA, 64+16)':22}{'-':>10}{mla_bytes_per_token(4, 64, 16):>16,.0f}")

torch.manual_seed(0)
moe = TopKMoE(d=256, hidden=512, n_experts=8, k=2)
x = torch.randn(4, 32, 256)
y = moe(x)
total = sum(p.numel() for p in moe.parameters())
print(f"MoE: total {total:,} params, active per token {moe.active_params():,} "
      f"({moe.active_params() / total:.0%}); expert load {moe.last_load.tolist()}")
