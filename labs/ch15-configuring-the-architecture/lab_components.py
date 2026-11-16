"""Lab 15b: component switches on one shape (4 x 160, byte vocabulary), same recipe and steps.

Each variant changes one field of SparrowConfig. Reports parameters, train FLOPs per token, KV bytes per
token, held-out bits per byte and ms per step, two seeds each. Appends to results-components.jsonl.
"""
import json
import torch
from common15 import HERE, SparrowConfig, corpus, param_count, train_run
from sparrow.model.config import flops_per_token

BASE = dict(vocab_size=256, context_length=128, d_model=160, n_layers=4, n_heads=10)
VARIANTS = [("baseline: SwiGLU, RMSNorm, tied, MHA 10:10", {}),
            ("GELU MLP, ffn_mult 4 (same params)", {"mlp": "gelu", "ffn_mult": 4}),
            ("LayerNorm", {"norm": "layer"}),
            ("untied output head", {"tie_embeddings": False}),
            ("QK-norm", {"qk_norm": True}),
            ("GQA 10:2", {"n_kv_heads": 2}),
            ("MQA 10:1", {"n_kv_heads": 1}),
            ("MoE 4 experts, top-2", {"mlp": "moe", "n_experts": 4, "experts_k": 2})]
tr_text, te_text = corpus()
tr = torch.tensor(list(tr_text.encode())); te = torch.tensor(list(te_text.encode()))
out = HERE / "results-components.jsonl"
done = {(r["variant"], r["seed"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
for seed in (0, 1):
    for name, kw in VARIANTS:
        if (name, seed) in done:
            continue
        cfg = SparrowConfig(**{**BASE, **kw}).validate()
        hkv = cfg.n_kv_heads or cfg.n_heads
        r = train_run(cfg, tr, te, len(te), steps=600, seed=seed)
        row = {"variant": name, "seed": seed, "total": param_count(cfg)["total"],
               "mflops_per_token": round(flops_per_token(cfg) / 1e6, 2),
               "kv_bytes_per_token_bf16": 2 * cfg.n_layers * hkv * cfg.head_dim * 2, **r}
        print(json.dumps(row), flush=True)
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
