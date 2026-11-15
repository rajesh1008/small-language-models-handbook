"""Chapter 4 lab: remove the 1/sqrt(d) scaling and watch softmax saturate."""
import math

import torch
import torch.nn.functional as F

torch.manual_seed(0)
T = 16
print(f"{'d':>5} {'std(scores) scaled':>20} {'max weight scaled':>18} {'std unscaled':>13} {'max weight unscaled':>20}")
for d in [4, 16, 64, 256, 1024]:
    q, k = torch.randn(T, d), torch.randn(T, d)
    raw = q @ k.T
    scaled = raw / math.sqrt(d)
    w_s, w_u = F.softmax(scaled, -1), F.softmax(raw, -1)
    print(f"{d:5d} {scaled.std():20.2f} {w_s.max(-1).values.mean():18.3f} "
          f"{raw.std():13.2f} {w_u.max(-1).values.mean():20.3f}")

# The gradient consequence. The softmax Jacobian is diag(w) - w w^T; when a row
# saturates towards one-hot, this matrix tends to zero and the scores stop learning.
def jacobian_norm(w_row):
    return (torch.diag(w_row) - torch.outer(w_row, w_row)).norm().item()


d = 1024
q, k = torch.randn(T, d), torch.randn(T, d)
for name, s in [("scaled", 1 / math.sqrt(d)), ("unscaled", 1.0)]:
    w = F.softmax((q @ k.T) * s, -1)
    norms = torch.tensor([jacobian_norm(r) for r in w])
    entropy = -(w * w.clamp_min(1e-12).log()).sum(-1)
    print(f"{name:9} softmax-Jacobian norm {norms.mean():.3f} | keys effectively attended "
          f"{entropy.exp().mean():.2f} of {T} | rows with max weight > 0.99: {(w.max(-1).values > 0.99).sum().item()}")
