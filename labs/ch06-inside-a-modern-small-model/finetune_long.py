"""Chapter 6 lab, recovery: briefly fine-tune Sparrow at 512 tokens with interpolated RoPE positions.

python finetune_long.py [steps]     # writes labs/ch06-inside-a-modern-small-model/runs-long/sparrow.pt
"""
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fieldnote import corpus as c  # noqa: E402
from sparrow.model.config import SparrowConfig  # noqa: E402
from sparrow.model.gpt import Sparrow  # noqa: E402
from sparrow.tokenizer.bpe import BPETokenizer  # noqa: E402

LONG, TRAIN, BATCH = 512, 128, 8
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 80
src = ROOT / "runs" / "sparrow-ch05"
out = Path(__file__).parent / "runs-long"
out.mkdir(exist_ok=True)
ck = torch.load(src / "sparrow.pt")
cfg = dict(ck["cfg"], context_length=LONG)
model = Sparrow(SparrowConfig(**cfg))
model.load_state_dict(ck["state"])
tok = BPETokenizer.load(src / "tokenizer.json")
hd = model.cfg.head_dim

inv = 1.0 / (10000.0 ** (torch.arange(0, hd, 2).float() / hd))
ang = torch.outer(torch.arange(LONG).float() * TRAIN / LONG, inv)   # position interpolation
for blk in model.blocks:
    blk.attn.cos, blk.attn.sin = ang.cos(), ang.sin()

torch.manual_seed(0)
rng = random.Random(123)                   # different seed from the evaluation set
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)
LEAD = " minutes. Unit returned to service.\n"
t0 = time.time()
for step in range(1, STEPS + 1):
    batch = []
    while len(batch) < BATCH:
        ids = tok.encode(LEAD + "".join(c.note(rng) for _ in range(20)))
        if len(ids) >= LONG + 1:
            batch.append(ids[:LONG + 1])
    b = torch.tensor(batch)
    _, loss = model(b[:, :-1].contiguous(), b[:, 1:].contiguous())
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if step % 10 == 0 or step == 1:
        print(f"step {step:>4}  loss {loss.item():.3f}  {time.time() - t0:.0f}s", flush=True)
torch.save({"cfg": ck["cfg"], "state": model.state_dict(), "rope": "interpolate x4"}, out / "sparrow.pt")
print("saved", out / "sparrow.pt")
