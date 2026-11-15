"""Chapter 5: read the residual stream after every block of the trained Sparrow (the "logit lens").

For each depth, apply the final RMSNorm and the tied output head to the residual stream as it stands,
and score next-token predictions. Also report the stream's size and how much each block changes it.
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

run = ROOT / "runs" / "sparrow-ch05"
ck = torch.load(run / "sparrow.pt")
model = Sparrow(SparrowConfig(**ck["cfg"])).eval()
model.load_state_dict(ck["state"])
tok = BPETokenizer.load(run / "tokenizer.json")

LEAD = " minutes. Unit returned to service.\n"
rng = random.Random(99)
seqs = []
while len(seqs) < 64:
    ids = tok.encode(LEAD + "".join(c.note(rng) for _ in range(3)))
    if len(ids) >= 129:
        seqs.append(ids[:129])
x = torch.tensor([s[:-1] for s in seqs])
y = torch.tensor([s[1:] for s in seqs])

print(f"{'after':<10}{'loss':>8}{'top-1 acc':>11}{'stream RMS':>12}{'block change':>14}")
with torch.no_grad():
    h = model.tok_emb(x)
    states = [("embedding", h, None)]
    for i, blk in enumerate(model.blocks):
        new = blk(h)
        states.append((f"block {i + 1}", new, (new - h).norm(dim=-1).mean() / h.norm(dim=-1).mean()))
        h = new
    for name, s, change in states:
        logits = model.lm_head(model.norm(s))
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).item()
        acc = (logits.argmax(-1) == y).float().mean().item()
        rms = s.pow(2).mean(-1).sqrt().mean().item()
        ch = f"{change.item():>13.2f}x" if change is not None else f"{'-':>14}"
        print(f"{name:<10}{loss:>8.3f}{acc:>10.1%}{rms:>12.2f}{ch}")
