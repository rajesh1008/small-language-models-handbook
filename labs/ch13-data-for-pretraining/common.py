"""Shared helpers for the Chapter 13 labs: load the cached sources and train a byte-level Sparrow briefly."""
import json, math, random, sys, time
from pathlib import Path

import torch

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from sparrow.model.config import SparrowConfig  # noqa: E402
from sparrow.model.gpt import Sparrow  # noqa: E402

DATA = HERE / "data"
torch.set_num_threads(2)          # the lab machine is shared; two threads keep it polite


def load_jsonl(name):
    return [json.loads(l) for l in (DATA / name).read_text().splitlines() if l.strip()]


def to_bytes(texts, sep=b"\x00"):
    """Concatenate documents as UTF-8 bytes with a separator byte between them (vocabulary 256)."""
    return torch.tensor(list(sep.join(t.encode("utf-8") for t in texts)), dtype=torch.long)


def batch(data, bs, ctx, g):
    ix = torch.randint(len(data) - ctx - 1, (bs,), generator=g)
    x = torch.stack([data[i:i + ctx] for i in ix])
    y = torch.stack([data[i + 1:i + ctx + 1] for i in ix])
    return x, y


@torch.no_grad()
def eval_loss(model, data, ctx=128, iters=40, bs=32, seed=0):
    model.eval()
    g = torch.Generator().manual_seed(seed)
    out = sum(model(*batch(data, bs, ctx, g))[1].item() for _ in range(iters)) / iters
    model.train()
    return out


def train_bytes(train, steps=500, ctx=128, bs=32, lr=2e-3, seed=1337, d=128, layers=4, log_every=0, evals=None):
    """Train a byte-level Sparrow; `evals` maps names to tensors scored at the end (and at each log)."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    cfg = SparrowConfig(vocab_size=256, context_length=ctx, d_model=d, n_layers=layers, n_heads=4)
    model = Sparrow(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    t0, hist = time.time(), []
    for step in range(steps + 1):
        frac = step / steps
        for grp in opt.param_groups:                       # warm-up then cosine decay
            grp["lr"] = lr * min(1.0, (step + 1) / 30) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        if log_every and step % log_every == 0 and evals:
            row = {k: round(eval_loss(model, v, ctx, iters=10), 3) for k, v in evals.items()}
            hist.append({"step": step, **row})
            print(f"step {step:4d} | " + " | ".join(f"{k} {v:.3f}" for k, v in row.items()), flush=True)
        if step == steps:
            break
        _, loss = model(*batch(train, bs, ctx, g))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    final = {k: round(eval_loss(model, v, ctx), 3) for k, v in (evals or {}).items()}
    return model, final, hist, time.time() - t0
