"""Lab 15a: loss versus shape at a fixed parameter count.

Byte-level Sparrows (vocabulary 256, so the embedding is negligible) with about 1.2M non-embedding
parameters, arranged from 1 layer of width 320 to 24 layers of width 64. Same data, steps, batch and
recipe; head size fixed at 16. Two seeds each. Usage: python shape_sweep.py [--steps 600]
"""
import argparse, json
import torch
from common15 import HERE, SparrowConfig, corpus, param_count, train_run

ap = argparse.ArgumentParser(); ap.add_argument("--steps", type=int, default=600)
ap.add_argument("--seeds", type=int, default=2); a = ap.parse_args()
SHAPES = [(1, 320), (2, 224), (4, 160), (8, 112), (12, 96), (24, 64)]
tr_text, te_text = corpus()
tr = torch.tensor(list(tr_text.encode())); te = torch.tensor(list(te_text.encode()))
n_bytes = len(te)
out = HERE / "results-shape.jsonl"
done = {(r["layers"], r["seed"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
for seed in range(a.seeds):
    for L, d in SHAPES:
        if (L, seed) in done:
            continue
        cfg = SparrowConfig(vocab_size=256, context_length=128, d_model=d, n_layers=L, n_heads=d // 16)
        pc = param_count(cfg)
        r = train_run(cfg, tr, te, n_bytes, steps=a.steps, seed=seed)
        row = {"layers": L, "d_model": d, "heads": d // 16, "non_embedding": pc["non_embedding"], "seed": seed, **r}
        print(json.dumps(row), flush=True)
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
