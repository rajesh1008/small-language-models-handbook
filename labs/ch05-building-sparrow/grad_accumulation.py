"""Chapter 5: gradient accumulation gives the same gradient as a big batch, if you scale the loss.

Compares the gradient of one batch of 32 with (a) four micro-batches of 8 summed naively and
(b) four micro-batches of 8 with each loss divided by 4. Also prints training memory by component.
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sparrow.model.config import SparrowConfig  # noqa: E402
from sparrow.model.gpt import Sparrow  # noqa: E402

torch.manual_seed(0)
cfg = SparrowConfig(vocab_size=512, context_length=128, d_model=192, n_layers=6, n_heads=6)
model = Sparrow(cfg)
x = torch.randint(0, 512, (32, 128))
y = torch.randint(0, 512, (32, 128))


def grads():
    return torch.cat([p.grad.flatten() for p in model.parameters()])


model.zero_grad()
model(x, y)[1].backward()
full = grads().clone()

for label, scale in [("naive sum of 4 micro-batches", 1.0), ("each micro-batch loss / 4", 0.25)]:
    model.zero_grad()
    for i in range(4):
        (model(x[i * 8:(i + 1) * 8], y[i * 8:(i + 1) * 8])[1] * scale).backward()
    acc = grads()
    rel = (acc - full).norm() / full.norm()
    print(f"{label:<30} relative difference from batch-32 gradient: {rel:.2e}")

n = model.num_params()
print(f"\nparameters: {n:,}")
for name, bytes_per in [("weights fp32", 4), ("gradients fp32", 4), ("AdamW m and v fp32", 8)]:
    print(f"{name:<22}{n * bytes_per / 2**20:>8.1f} MiB")
print(f"{'total (16 B/param)':<22}{n * 16 / 2**20:>8.1f} MiB, before activations")
