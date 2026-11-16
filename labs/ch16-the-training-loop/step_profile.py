"""Lab 16h: where a training step's time goes, and how micro-batch size changes throughput.

Times data, forward, backward, clip and optimiser separately for the 128 x 4 byte Sparrow on CPU,
for micro-batches of 4, 16 and 64 sequences of 128 bytes. Medians over 30 steps after 5 warm-up steps.
"""
import statistics, time
import torch
from common16 import batcher, data, model, dump

d = data()
gb = batcher(d["train"])
rows = []
for bs in (4, 16, 64):
    m = model(0)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.1)
    g = torch.Generator().manual_seed(0)
    parts = {k: [] for k in ("data", "forward", "backward", "clip", "optimizer")}
    for step in range(35):
        t0 = time.perf_counter(); x, y = gb(bs, g)
        t1 = time.perf_counter(); _, loss = m(x, y)
        t2 = time.perf_counter(); opt.zero_grad(set_to_none=True); loss.backward()
        t3 = time.perf_counter(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        t4 = time.perf_counter(); opt.step()
        t5 = time.perf_counter()
        if step >= 5:
            for k, a, b in zip(parts, (t0, t1, t2, t3, t4), (t1, t2, t3, t4, t5)):
                parts[k].append(b - a)
    med = {k: statistics.median(v) * 1000 for k, v in parts.items()}
    total = sum(med.values())
    r = {"micro_batch": bs, **{f"{k}_ms": round(v, 2) for k, v in med.items()}, "total_ms": round(total, 1),
         "tokens_per_s": round(bs * 128 / (total / 1000)), "optimizer_share": round(med["optimizer"] / total, 3),
         "gflops_per_s": round(6 * 819840 * bs * 128 / (total / 1000) / 1e9, 2)}
    rows.append(r)
    print(r, flush=True)
dump(rows, "results-profile.json")
