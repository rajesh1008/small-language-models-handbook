"""Lab 16i: how often clipping is active, with and without warm-up, at a good and a hot learning rate.

Logs the unclipped gradient norm every step (clip threshold 1.0) and reports the fraction of clipped steps
early (steps 0-49) and late (steps 250-399), the median norm late, and the held-out loss.
"""
import json, statistics
from common16 import TrainConfig, batcher, data, dump, held_out, model, train

d = data(); gb = batcher(d["train"])
rows = []
for lr in (3e-3, 1e-2):
    for warm in (0, 40):
        m = model()
        h = train(m, gb, TrainConfig(steps=400, micro_batch=16, lr=lr, warmup=warm, log_every=1, clip=1.0))
        g = [r["grad_norm"] for r in h if isinstance(r.get("grad_norm"), float)]
        early, late = g[:50], g[250:400]
        r = {"lr": lr, "warmup": warm,
             "clipped_early": round(sum(x > 1.0 for x in early) / len(early), 2),
             "clipped_late": round(sum(x > 1.0 for x in late) / len(late), 2),
             "max_norm_early": round(max(early), 2), "median_norm_late": round(statistics.median(late), 3),
             "final_train": h[-1]["loss"], "held_out": held_out(m, d["test"], n=48)}
        print(json.dumps(r), flush=True); rows.append(r)
dump(rows, "results-clip.json")
