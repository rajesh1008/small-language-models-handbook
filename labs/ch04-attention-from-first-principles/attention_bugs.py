"""Chapter 4: five classic attention bugs, injected into the trained Sparrow at inference.

Each variant replaces sparrow.model.attention.attention_weights with a buggy version and measures
loss on fresh windows. The weights are unchanged; only the attention arithmetic is wrong.
"""
import math
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fieldnote import corpus as c  # noqa: E402
import sparrow.model.attention as A  # noqa: E402
from sparrow.model.config import SparrowConfig  # noqa: E402
from sparrow.model.gpt import Sparrow  # noqa: E402
from sparrow.tokenizer.bpe import BPETokenizer  # noqa: E402

run = ROOT / "runs" / "sparrow-ch05"
ck = torch.load(run / "sparrow.pt")
model = Sparrow(SparrowConfig(**ck["cfg"])).eval()
model.load_state_dict(ck["state"])
tok = BPETokenizer.load(run / "tokenizer.json")
LEAD = " minutes. Unit returned to service.\n"
rng = random.Random(11)
seqs = []
while len(seqs) < 48:
    ids = tok.encode(LEAD + "".join(c.note(rng) for _ in range(3)))
    if len(ids) >= 129:
        seqs.append(ids[:129])
x = torch.tensor([s[:-1] for s in seqs])
y = torch.tensor([s[1:] for s in seqs])
correct = A.attention_weights


def mask_fill(scores, diagonal):
    T = scores.shape[-1]
    m = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=diagonal)
    return scores.masked_fill(m, float("-inf"))


def no_mask(q, k, scale=True, causal=True):
    return torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1]), dim=-1)


def mask_self_too(q, k, scale=True, causal=True):          # diagonal=0: a token cannot see itself
    s = mask_fill(q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1]), 0)
    s[..., 0, 0] = 0.0                                       # keep row 0 finite
    return torch.softmax(s, dim=-1)


def softmax_wrong_dim(q, k, scale=True, causal=True):      # normalise over queries, not keys
    s = mask_fill(q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1]), 1)
    return torch.nan_to_num(torch.softmax(s, dim=-2))


def scale_by_d(q, k, scale=True, causal=True):              # divide by d instead of sqrt(d)
    return torch.softmax(mask_fill(q @ k.transpose(-2, -1) / q.shape[-1], 1), dim=-1)


def mask_one_late(q, k, scale=True, causal=True):           # diagonal=2: sees one future token
    return torch.softmax(mask_fill(q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1]), 2), dim=-1)


print(f"{'variant':<34}{'loss':>8}")
for name, fn in [("correct", correct), ("no causal mask", no_mask),
                 ("mask one position late (sees t+1)", mask_one_late),
                 ("mask hides the token itself", mask_self_too),
                 ("softmax over queries (dim=-2)", softmax_wrong_dim),
                 ("divide by d, not sqrt(d)", scale_by_d)]:
    A.attention_weights = fn
    with torch.no_grad():
        logits, _ = model(x)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).item()
    print(f"{name:<34}{loss:>8.3f}")
A.attention_weights = correct
