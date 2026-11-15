"""Chapter 4: look inside a trained Sparrow's attention (needs the Chapter 5 checkpoint).

For each layer, report the average weight on the first position of the window,
the average entropy expressed as 'effective keys', and the average distance attended.
"""
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fieldnote.corpus import build_corpus  # noqa: E402
from sparrow.model.attention import apply_rope, attention_weights  # noqa: E402
from sparrow.model.config import SparrowConfig  # noqa: E402
from sparrow.model.gpt import Sparrow  # noqa: E402
from sparrow.tokenizer.bpe import BPETokenizer  # noqa: E402

run = ROOT / "runs" / "sparrow-ch05"
ck = torch.load(run / "sparrow.pt")
model = Sparrow(SparrowConfig(**ck["cfg"])).eval()
model.load_state_dict(ck["state"])
tok = BPETokenizer.load(run / "tokenizer.json")
ids = tok.encode(build_corpus(40, seed=321))
T = 128
x = torch.stack([torch.tensor(ids[i:i + T]) for i in range(0, 8 * 97, 97)])  # 8 windows, arbitrary starts

captured = []


def hook(mod, inputs, _out):
    h = inputs[0]
    B, T_, _ = h.shape
    hd = mod.cfg.head_dim
    q = mod.q_proj(h).view(B, T_, mod.n_heads, hd).transpose(1, 2)
    k = mod.k_proj(h).view(B, T_, mod.n_kv, hd).transpose(1, 2)
    if mod.cfg.rope:
        q, k = apply_rope(q, mod.cos, mod.sin), apply_rope(k, mod.cos, mod.sin)
    captured.append(attention_weights(q, k))


for blk in model.blocks:
    blk.attn.register_forward_hook(hook)
with torch.no_grad():
    model(x)

pos = torch.arange(T)
dist = (pos[:, None] - pos[None, :]).clamp(min=0).float()
print(f"{'layer':>5} {'weight on first pos':>20} {'top head':>9} {'effective keys':>15} {'mean distance':>14}")
for i, w in enumerate(captured):
    rows = w[..., 32:, :]  # queries with at least 32 visible keys
    first = rows[..., 0].mean().item()
    top = rows[..., 0].mean(dim=(0, 2)).max().item()
    ent = -(rows.clamp_min(1e-12).log() * rows).sum(-1)
    eff = ent.exp().mean().item()
    md = (rows * dist[32:]).sum(-1).mean().item()
    print(f"{i:>5} {first:>20.3f} {top:>9.3f} {eff:>15.2f} {md:>14.1f}")
print(f"uniform attention over the same rows would give first-pos weight "
      f"{sum(1 / (t + 1) for t in range(32, T)) / (T - 32):.3f}")
