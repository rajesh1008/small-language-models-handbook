"""Chapter 4: attention without positions cannot tell word order; RoPE makes scores relative."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sparrow.model.attention import apply_rope, attention_weights, rope_tables  # noqa: E402

torch.manual_seed(0)
x = torch.randn(1, 1, 3, 8)                      # three tokens: A, B, C
perm = torch.tensor([2, 0, 1])                   # reorder to C, A, B
w = attention_weights(x, x, causal=False)
w_p = attention_weights(x[:, :, perm], x[:, :, perm], causal=False)
print("no positions, same weights after reordering:",
      torch.allclose(w_p[0, 0], w[0, 0][perm][:, perm]))

cos, sin = rope_tables(8, 64)
q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)


def score(m, n):
    qm = apply_rope(q.expand(1, 1, m + 1, 8), cos, sin)[..., m, :]
    kn = apply_rope(k.expand(1, 1, n + 1, 8), cos, sin)[..., n, :]
    return (qm * kn).sum().item()


for m, n in [(5, 2), (12, 9), (40, 37), (5, 4)]:
    print(f"RoPE score, query at {m:2d}, key at {n:2d} (offset {m - n}): {score(m, n):+.4f}")
