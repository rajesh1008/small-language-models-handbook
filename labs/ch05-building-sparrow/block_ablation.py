"""Chapter 5 lab 5c: what does each part of the block buy? Train five 12-layer variants briefly.

Variants: the Sparrow block (pre-norm RMSNorm + SwiGLU + residuals), LayerNorm, GELU MLP,
post-norm (normalise after adding, as in the 2017 transformer), and no residual connections.
Same data, seed, optimiser and steps for all. Prints validation loss at three points and the
gradient norm reaching the first block at step 0.
"""
import argparse
import math
import sys
import time
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fieldnote.corpus import build_corpus  # noqa: E402
from sparrow.data.text import get_batch, train_val_split  # noqa: E402
from sparrow.model.config import SparrowConfig  # noqa: E402
from sparrow.model.gpt import Sparrow  # noqa: E402
from sparrow.tokenizer.bpe import BPETokenizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--steps", type=int, default=150)
ap.add_argument("--layers", type=int, default=12)
ap.add_argument("--warmup", type=int, default=12)
ap.add_argument("--only", default="", help="comma-separated variant names to run")
args = ap.parse_args()
STEPS, LR, BS = args.steps, args.lr, 16
EVERY = STEPS // 3
torch.set_num_threads(2)
tok = BPETokenizer.load(ROOT / "runs" / "sparrow-ch05" / "tokenizer.json")
train, val = train_val_split(tok.encode(build_corpus(1500)))


def post_norm(self, x):
    x = self.norm1(x + self.attn(x))
    return self.norm2(x + self.mlp(x))


def no_residual(self, x):
    x = self.attn(self.norm1(x))
    return self.mlp(self.norm2(x))


VARIANTS = [("sparrow block", {}, None), ("layernorm", {"norm": "layer"}, None),
            ("gelu mlp", {"mlp": "gelu"}, None), ("post-norm", {}, post_norm),
            ("no residual", {}, no_residual)]
only = [v.strip() for v in args.only.split(",") if v.strip()]
print(f"lr {LR}, seed {args.seed}, steps {STEPS}, layers {args.layers}, warm-up {args.warmup}")
print(f"{'variant':<14}{'params':>9}{'grad@blk1':>11}" + "".join(f"{'val@' + str(EVERY * i):>9}" for i in (1, 2, 3)) + f"{'sec':>6}")
for name, overrides, fwd in VARIANTS:
    if only and name not in only:
        continue
    torch.manual_seed(args.seed)
    g = torch.Generator().manual_seed(args.seed)
    cfg = SparrowConfig(vocab_size=tok.vocab_size, context_length=64, d_model=64, n_layers=args.layers,
                        n_heads=4, **overrides)
    m = Sparrow(cfg)
    if fwd:
        for blk in m.blocks:
            blk.forward = types.MethodType(fwd, blk)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.1)
    vals, t0, g1 = [], time.time(), None
    for step in range(1, STEPS + 1):
        lr = LR * min(1, step / max(args.warmup, 1)) * (0.55 + 0.45 * math.cos(math.pi * step / STEPS))
        for group in opt.param_groups:
            group["lr"] = lr
        x, y = get_batch(train, BS, 64, g)
        _, loss = m(x, y)
        opt.zero_grad()
        loss.backward()
        if g1 is None:
            g1 = sum(p.grad.norm() ** 2 for p in m.blocks[0].parameters()).sqrt().item()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if step % EVERY == 0:
            m.eval()
            with torch.no_grad():
                vals.append(sum(m(*get_batch(val, 32, 64, g))[1].item() for _ in range(8)) / 8)
            m.train()
    print(f"{name:<14}{m.num_params():>9,}{g1:>11.4f}" + "".join(f"{v:>9.3f}" for v in vals)
          + f"{time.time() - t0:>6.0f}", flush=True)
