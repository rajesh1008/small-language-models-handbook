"""Chapter 6: same parameter budget, different shapes. Parameters, KV bytes per token and
measured single-token forward latency on this CPU (batch 1, one thread to reduce contention noise)."""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sparrow.model.config import SparrowConfig  # noqa: E402
from sparrow.model.gpt import Sparrow  # noqa: E402

torch.set_num_threads(1)
torch.manual_seed(0)
SHAPES = [("wide-shallow", 4, 576, 9), ("balanced", 12, 336, 6), ("deep-thin", 32, 208, 4)]
print(f"{'shape':<13}{'layers':>7}{'d_model':>8}{'params':>12}{'KV B/token (bf16)':>19}{'ms/token':>10}")
for name, L, d, h in SHAPES:
    cfg = SparrowConfig(vocab_size=512, context_length=128, d_model=d, n_layers=L, n_heads=h)
    m = Sparrow(cfg).eval()
    x = torch.randint(0, 512, (1, 1))
    with torch.no_grad():
        for _ in range(20):
            m(x)
        times = []
        for _ in range(7):
            t = time.perf_counter()
            for _ in range(50):
                m(x)
            times.append((time.perf_counter() - t) / 50 * 1000)
    kv = 2 * L * d * 2
    print(f"{name:<13}{L:>7}{d:>8}{m.num_params():>12,}{kv:>19,}{sorted(times)[3]:>10.2f}")
