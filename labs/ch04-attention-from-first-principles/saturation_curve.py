"""Chapter 4: how peaked does softmax get as head dimension grows, with and without 1/sqrt(d)?
Random queries and keys with unit-variance entries, 64 keys per query, 2,000 queries."""
import torch

torch.manual_seed(0)
print(f"{'d':>6} {'max weight, unscaled':>21} {'max weight, scaled':>19}")
for d in [4, 16, 64, 256, 1024]:
    q, k = torch.randn(2000, d), torch.randn(64, d)
    s = q @ k.T
    un = torch.softmax(s, -1).max(-1).values.mean().item()
    sc = torch.softmax(s / d ** 0.5, -1).max(-1).values.mean().item()
    print(f"{d:>6} {un:>21.3f} {sc:>19.3f}")
