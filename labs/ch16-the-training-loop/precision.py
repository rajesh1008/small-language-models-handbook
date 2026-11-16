"""Lab 16d: what fp16 does to real gradients, and what each precision costs on this CPU.

1. Train Sparrow 150 steps in fp32, take one batch's gradients, and count how many values fp16 cannot
   represent (flush to zero below 6e-8, or become subnormal below 6.1e-5), with and without a scale of 2^16.
2. Time 30 training steps in fp32, bf16 autocast and fp16 autocast.
"""
import time
import torch
from common16 import TrainConfig, batcher, data, model, train

d = data(); gb = batcher(d["train"])
m = model()
train(m, gb, TrainConfig(steps=150, micro_batch=16, warmup=20, log_every=1000))
x, y = gb(16, torch.Generator().manual_seed(5))
m.zero_grad(); m(x, y)[1].backward()
g = torch.cat([p.grad.flatten() for p in m.parameters()]).double()
g = g[g != 0]
tiny, sub = 2 ** -24, 2 ** -14
print(f"gradient values: {g.numel():,}; median |g| {g.abs().median():.2e}; smallest |g| {g.abs().min():.2e}")
for scale in (1, 2 ** 16):
    s = g.abs() * scale
    z = (s < tiny / 2).double().mean().item(); sn = ((s >= tiny / 2) & (s < sub)).double().mean().item()
    inf = (s > 65504).double().mean().item()
    print(f"scale {scale:>6}: flush to zero {z:6.2%} | subnormal (lost precision) {sn:6.2%} | overflow {inf:.4%}")

for prec in ("fp32", "bf16", "fp16"):
    mm = model()
    t = time.time()
    train(mm, gb, TrainConfig(steps=30, micro_batch=16, warmup=5, precision=prec, log_every=1000))
    print(f"{prec}: {(time.time() - t) / 30 * 1000:.0f} ms per step")
