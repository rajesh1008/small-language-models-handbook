"""Chapter 7 lab: predict decode speed on THIS machine, first from FLOPs (wrong), then from bandwidth.

Simulates decode of a dense model as a stack of matrix-vector products over ~1 GB of fp32 weights.
"""
import time

import torch

torch.manual_seed(0)
LAYERS, D, FF = 16, 1024, 4096                       # 16 x (4*D*D + 3*D*FF) = ~268M params
weights = [(torch.randn(4 * D, D), torch.randn(3 * FF, D)) for _ in range(LAYERS)]
n_params = sum(a.numel() + b.numel() for a, b in weights)
n_bytes = n_params * 4


def best_of(fn, reps=5):
    fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)


# 1. Measure the machine: peak matmul FLOP/s and streaming bandwidth.
A, B = torch.randn(2048, 2048), torch.randn(2048, 2048)
flops = 2 * 2048 ** 3 / best_of(lambda: A @ B)
big = torch.randn(n_params // 4)                     # 1/4 of the weights, read and reduced
bandwidth = big.numel() * 4 / best_of(lambda: big.sum())
print(f"model: {n_params / 1e6:.0f}M params, {n_bytes / 1e9:.2f} GB fp32")
print(f"machine: {flops / 1e9:.0f} GFLOP/s matmul, {bandwidth / 1e9:.1f} GB/s read bandwidth, "
      f"ridge {flops / bandwidth:.0f} FLOP/byte")


def decode(batch):
    x = torch.randn(batch, D)
    for a, b in weights:
        a_out = x @ a.T                                # attention projections (4 x D x D)
        f_out = x @ b.T                                # SwiGLU gate/up/down approximated (3 x FF x D)
        x = x + a_out[:, :D] * 1e-3 + f_out[:, :D] * 1e-3
    return x


print(f"\n{'batch':>5} {'FLOP-based':>11} {'roofline':>10} {'measured':>9}   tokens/s (all sequences)")
for batch in [1, 4, 16, 64, 256]:
    t = best_of(lambda: decode(batch), reps=3)
    pred_flops = flops / (2 * n_params)               # tokens/s if compute-bound
    pred_bw = bandwidth / n_bytes * batch             # weights read once per step, shared by the batch
    print(f"{batch:>5} {pred_flops:>11.0f} {min(pred_bw, pred_flops):>10.1f} {batch / t:>9.1f}")
