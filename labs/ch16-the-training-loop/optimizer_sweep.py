"""Lab 16e, part 2: give each optimiser its own best learning rate before comparing them.

Four peak learning rates for AdamW and for Muon, 600 steps each, cosine schedule, same seed and data.
"""
import json
from common16 import HERE, TrainConfig, batcher, data, held_out, model, train

d = data(); gb = batcher(d["train"])
rows = []
for opt in ("adamw", "muon"):
    for lr in (1e-3, 3e-3, 1e-2, 2e-2):
        m = model()
        h = train(m, gb, TrainConfig(steps=600, micro_batch=16, lr=lr, warmup=40, optimizer=opt, log_every=100))
        r = {"optimizer": opt, "lr": lr, "final_train": h[-1]["loss"], "held_out": held_out(m, d["test"], n=48)}
        print(json.dumps(r), flush=True)
        rows.append(r)
(HERE / "results-optim-sweep.json").write_text(json.dumps(rows))
