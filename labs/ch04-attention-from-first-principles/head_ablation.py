"""Chapter 4: which of Sparrow's 36 attention heads matter? Remove each one and measure the loss.

A head is removed by zeroing its slice of the attention output before the output projection,
so the rest of the model is untouched. Also: what happens with no position information at all?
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
H, hd = model.cfg.n_heads, model.cfg.head_dim

LEAD = " minutes. Unit returned to service.\n"
rng = random.Random(4)
seqs = []
while len(seqs) < 48:
    ids = tok.encode(LEAD + "".join(c.note(rng) for _ in range(3)))
    if len(ids) >= 129:
        seqs.append(ids[:129])
x = torch.tensor([s[:-1] for s in seqs])
y = torch.tensor([s[1:] for s in seqs])


def loss():
    with torch.no_grad():
        logits, _ = model(x)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).item()


base = loss()
print(f"baseline loss {base:.3f}\n")
rows = []
for li, blk in enumerate(model.blocks):
    o = blk.attn.o_proj
    for h in range(H):
        def hook(mod, inp, h=h):
            z = inp[0].clone()
            z[..., h * hd:(h + 1) * hd] = 0
            return (z,)
        handle = o.register_forward_pre_hook(hook)
        rows.append((loss() - base, li, h))
        handle.remove()
print("layer " + " ".join(f"  head{h}" for h in range(H)))
for li in range(len(model.blocks)):
    print(f"{li:>5} " + " ".join(f"{d:>+7.3f}" for d, l, h in rows if l == li))
rows.sort(reverse=True)
print("\nlargest:", ", ".join(f"L{l}H{h} {d:+.3f}" for d, l, h in rows[:3]))
print(f"heads costing < 0.01 nats when removed: {sum(d < 0.01 for d, _, _ in rows)} of {len(rows)}")

# remove whole layers' attention at once (individual heads may be redundant with each other)
def zero_all(mod, inp):
    return (torch.zeros_like(inp[0]),)


for name, layers in [("all heads in layer 0", [0]), ("all heads in layers 1-5", [1, 2, 3, 4, 5])]:
    hs = [model.blocks[i].attn.o_proj.register_forward_pre_hook(zero_all) for i in layers]
    print(f"remove {name}: loss {loss():.3f}")
    for hnd in hs:
        hnd.remove()

# remove all position information: RoPE angles set to zero (cos = 1, sin = 0)
for blk in model.blocks:
    blk.attn.cos, blk.attn.sin = torch.ones_like(blk.attn.cos), torch.zeros_like(blk.attn.sin)
print(f"\nno positions (RoPE disabled): loss {loss():.3f}")
