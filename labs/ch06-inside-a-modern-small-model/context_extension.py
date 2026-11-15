"""Chapter 6 lab: run Sparrow (trained at 128 tokens) on 512-token inputs, with and without RoPE scaling.

Variants change only the RoPE tables; the weights are untouched.
  extrapolate : positions 0..511 with the original frequencies
  interpolate : positions squeezed by 128/512 (position interpolation)
  ntk         : base raised so the slowest frequencies stretch by 4x ("NTK-aware" scaling)
Usage: python context_extension.py [checkpoint_dir]
"""
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fieldnote import corpus as c  # noqa: E402
from sparrow.model.config import SparrowConfig  # noqa: E402
from sparrow.model.gpt import Sparrow  # noqa: E402
from sparrow.tokenizer.bpe import BPETokenizer  # noqa: E402

LONG, TRAIN = 512, 128
run = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs" / "sparrow-ch05"
ck = torch.load(run / "sparrow.pt")
cfg = dict(ck["cfg"], context_length=LONG)
model = Sparrow(SparrowConfig(**cfg)).eval()
model.load_state_dict(ck["state"])
tok = BPETokenizer.load(ROOT / "runs" / "sparrow-ch05" / "tokenizer.json")
hd = model.cfg.head_dim
torch.manual_seed(0)


def tables(scale_positions=1.0, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, hd, 2).float() / hd))
    ang = torch.outer(torch.arange(LONG).float() * scale_positions, inv)
    return ang.cos(), ang.sin()


VARIANTS = {
    "extrapolate": tables(),
    "interpolate": tables(scale_positions=TRAIN / LONG),
    "ntk": tables(base=10000.0 * (LONG / TRAIN) ** (hd / (hd - 2))),
}

LEAD = " minutes. Unit returned to service.\n"   # familiar first token (Chapter 5, Lab 5b)
rng = random.Random(7)
seqs = []
while len(seqs) < 32:
    ids = tok.encode(LEAD + "".join(c.note(rng) for _ in range(20)))
    if len(ids) >= LONG + 1:
        seqs.append(ids[:LONG + 1])
x = torch.tensor([s[:-1] for s in seqs])
y = torch.tensor([s[1:] for s in seqs])

buckets = [(0, 128), (128, 256), (256, 512)]
print(f"{'variant':<12}" + "".join(f"{f'pos {a}-{b - 1}':>14}" for a, b in buckets))
for name, (cos, sin) in VARIANTS.items():
    for blk in model.blocks:
        blk.attn.cos, blk.attn.sin = cos, sin
    with torch.no_grad():
        logits, _ = model(x)
    loss = F.cross_entropy(logits.transpose(1, 2), y, reduction="none").mean(0)
    print(f"{name:<12}" + "".join(f"{loss[a:b].mean().item():>14.3f}" for a, b in buckets))
