"""Chapter 4: why the KV cache exists. Same outputs, far less work per new token."""
import math
import time

import torch
import torch.nn.functional as F

torch.manual_seed(0)
d, T = 64, 512
Wq, Wk, Wv = (torch.randn(d, d) / math.sqrt(d) for _ in range(3))
x = torch.randn(T, d)


def attend(q, k, v):  # q: (n, d) attends to k, v: (m, d), causal within the last n rows
    s = q @ k.T / math.sqrt(d)
    n, m = s.shape
    s = s.masked_fill(torch.ones(n, m, dtype=torch.bool).triu(m - n + 1), float("-inf"))
    return F.softmax(s, -1) @ v


t0 = time.perf_counter()
full = [attend((x[:t] @ Wq), x[:t] @ Wk, x[:t] @ Wv)[-1] for t in range(1, T + 1)]
t_full = time.perf_counter() - t0

t0 = time.perf_counter()
K, V, cached = torch.empty(0, d), torch.empty(0, d), []
for t in range(T):
    K, V = torch.cat([K, x[t:t + 1] @ Wk]), torch.cat([V, x[t:t + 1] @ Wv])
    cached.append(attend(x[t:t + 1] @ Wq, K, V)[-1])
t_cache = time.perf_counter() - t0

print("outputs identical:", torch.allclose(torch.stack(full), torch.stack(cached), atol=1e-5))
print(f"recompute everything: {t_full:.2f} s   with KV cache: {t_cache:.2f} s   "
      f"speed-up {t_full / t_cache:.0f}x for {T} tokens")
print(f"cache size: {2 * T * d * 4 / 1024:.0f} KiB in fp32 for one head of width {d}")
