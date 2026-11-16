"""Lab 15: a model that is mostly a dictionary.

Two Sparrows with about the same total parameters and about the same training FLOPs per token.
Failure: a published 151,669-entry vocabulary (Qwen3's tokenizer) on a 64-wide, 2-layer model, so the
embedding table holds most of the budget. Recovery: the Chapter 14 16,384-entry BPE on 7 layers of 256.
Scored in bits per byte on the same held-out text. Usage: python lab_vocab_budget.py [--steps 600]
Equal wall-clock follow-up: python lab_vocab_budget.py --only recovery --steps 1500 --label " (equal wall-clock)"
"""
import argparse, json
import torch
from tokenizers import Tokenizer
from common15 import HERE, ROOT, SparrowConfig, corpus, param_count, train_run
from sparrow.model.config import flops_per_token

ap = argparse.ArgumentParser(); ap.add_argument("--steps", type=int, default=600)
ap.add_argument("--only", choices=["failure", "recovery"], default=None)
ap.add_argument("--label", default=""); a = ap.parse_args()
tr_text, te_text = corpus()
n_bytes = len(te_text.encode())


def qwen():
    from transformers import AutoTokenizer
    t = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    return lambda s: t(s, add_special_tokens=False)["input_ids"], len(t)


def sparrow16k():
    t = Tokenizer.from_file(str(ROOT / "labs/ch14-training-a-tokenizer/tok-bpe-16384.json"))
    return lambda s: t.encode(s).ids, t.get_vocab_size()


RUNS = [("failure: big vocabulary, tiny body", qwen, dict(d_model=64, n_layers=2, n_heads=4)),
        ("recovery: 16K vocabulary, deeper body", sparrow16k, dict(d_model=256, n_layers=7, n_heads=8))]
for name, make, shape in RUNS:
    if a.only and not name.startswith(a.only):
        continue
    name = name + a.label
    enc, V = make()
    tr, te = torch.tensor(enc(tr_text)), torch.tensor(enc(te_text))
    cfg = SparrowConfig(vocab_size=V, context_length=128, **shape)
    pc = param_count(cfg)
    r = train_run(cfg, tr, te, n_bytes, steps=a.steps, log=True)
    row = {"run": name, "steps": a.steps, "vocab": V, **shape, "params": pc["total"], "embedding_share": round(pc["embedding"] / pc["total"], 3),
           "train_flops_per_token": flops_per_token(cfg), "bytes_per_token": round(len(tr_text.encode()) / len(tr), 2), **r}
    print(json.dumps(row), flush=True)
    with (HERE / "results-vocab-budget.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
