"""Lab 16e: AdamW against Muon, and cosine against warm-up-stable-decay, at equal steps.

Each run: Sparrow 128 x 4, 600 steps of 16 x 128 bytes, lr 3e-3, warm-up 40, clip 1.0.
The WSD run with 375 steps shares its first 300 steps with the 600-step WSD run (the schedule is
constant there), so it is the "decay early from a stable checkpoint" branch.
"""
import json, time
from common16 import HERE, TrainConfig, batcher, data, held_out, model, train

d = data(); gb = batcher(d["train"])
RUNS = [("adamw cosine 600", dict(optimizer="adamw", schedule="cosine", steps=600)),
        ("muon cosine 600", dict(optimizer="muon", schedule="cosine", steps=600)),
        ("adamw wsd 600", dict(optimizer="adamw", schedule="wsd", steps=600)),
        ("adamw wsd 375 (branch at 300)", dict(optimizer="adamw", schedule="wsd", steps=375)),
        ("adamw cosine 375", dict(optimizer="adamw", schedule="cosine", steps=375))]
rows = []
for name, kw in RUNS:
    m = model(); t = time.time()
    h = train(m, gb, TrainConfig(micro_batch=16, lr=3e-3, warmup=40, log_every=25, **kw))
    r = {"run": name, "final_train": h[-1]["loss"], "held_out": held_out(m, d["test"], n=48), "seconds": round(time.time() - t),
         "curve": [(x["step"], x["loss"]) for x in h]}
    print(json.dumps({k: v for k, v in r.items() if k != "curve"}), flush=True)
    rows.append(r)
(HERE / "results-optim.json").write_text(json.dumps(rows))
