"""Chapter 6 lab: a mixture-of-experts router collapses without a balancing loss, then recovers.

Task: learn a fixed random function made of eight different 'skills', one per input cluster.
A healthy router sends each cluster to its own experts; a collapsed one sends almost
everything to one or two experts and the rest never learn.
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sparrow.model.moe import TopKMoE  # noqa: E402

D, E, K = 32, 8, 2
BIAS = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0


def make_task(seed=0):
    g = torch.Generator().manual_seed(seed)
    centres = torch.randn(E, D, generator=g) * 3
    common = torch.ones(D) * 2.0          # hidden states share a large common direction, as in real models
    teachers = [torch.randn(D, D, generator=g) / D ** 0.5 for _ in range(E)]

    def sample(n):
        c = torch.randint(E, (n,), generator=g)
        x = common + centres[c] + torch.randn(n, D, generator=g)
        y = torch.stack([torch.tanh(x[i] @ teachers[c[i]]) for i in range(n)])
        return x, y
    return sample


def train(aux_weight, steps=600, seed=0):
    torch.manual_seed(seed)
    sample = make_task(seed)
    moe = TopKMoE(D, 64, n_experts=E, k=K)
    with torch.no_grad():                      # a router that starts with a mild favourite,
        moe.router.weight[:2] += BIAS / D      # two experts start slightly aligned with the common direction
    opt = torch.optim.AdamW(moe.parameters(), lr=3e-3)
    for step in range(steps + 1):
        x, y = sample(256)
        out = moe(x[None])[0]
        task = F.mse_loss(out, y)
        loss = task + aux_weight * moe.aux_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 200 == 0:
            load = (moe.last_load.float() / moe.last_load.sum()).tolist()
            used = sum(v > 0.02 for v in load)
            print(f"  step {step:3d} task loss {task.item():.4f} balance loss {moe.aux_loss.item():.2f} "
                  f"experts used {used}/{E} load " + " ".join(f"{v:.2f}" for v in load))
    return task.item()


print("=== failure: no load-balancing loss ===")
bad = train(0.0)
print("=== recovery: load-balancing loss weight 0.01 ===")
good = train(0.01)
print(f"final task loss  without balancing {bad:.4f}  with balancing {good:.4f}")
