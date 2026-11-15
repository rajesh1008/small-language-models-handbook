"""Chapter 4: stable softmax, and exact attention computed in tiles (the idea behind FlashAttention)."""
import math

import torch

# 1. Naive softmax overflows in half precision; subtracting the max fixes it exactly.
s = torch.tensor([10.0, 11.0, 12.0], dtype=torch.float16)
naive = torch.exp(s) / torch.exp(s).sum()
stable = torch.exp(s - s.max()) / torch.exp(s - s.max()).sum()
print("fp16 exp(12) =", torch.exp(torch.tensor(12.0, dtype=torch.float16)).item())
print("naive fp16 softmax :", naive.tolist())
print("stable fp16 softmax:", [round(v, 4) for v in stable.tolist()])

# 2. Attention for one query over T keys, processed in blocks with a running max and sum.
torch.manual_seed(0)
T, d, block = 4096, 64, 256
q, K, V = torch.randn(d), torch.randn(T, d), torch.randn(T, d)
scores = K @ q / math.sqrt(d)
reference = torch.softmax(scores, 0) @ V                 # materialises all T weights

m, l, acc = torch.tensor(-math.inf), torch.tensor(0.0), torch.zeros(d)
for start in range(0, T, block):
    sb = K[start:start + block] @ q / math.sqrt(d)       # scores for this block only
    m_new = torch.maximum(m, sb.max())
    scale = torch.exp(m - m_new)                         # rescale what we accumulated so far
    p = torch.exp(sb - m_new)
    l = l * scale + p.sum()
    acc = acc * scale + p @ V[start:start + block]
    m = m_new
tiled = acc / l
print(f"tiled vs full attention: max abs difference {(tiled - reference).abs().max().item():.2e}")
print(f"score memory per query: full {T * 4 / 1024:.0f} KiB, tiled {block * 4 / 1024:.0f} KiB "
      f"(block of {block}); for T x T scores at T={T}: {T * T * 4 / 2**20:.0f} MiB per head")
