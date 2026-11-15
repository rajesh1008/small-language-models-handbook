"""Chapter 5: the same trained Sparrow, two prompts, very different text.

Shows how the first token of a prompt matters to a model trained on windows that
start at random offsets, and how temperature and top-k change samples.
"""
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fieldnote.corpus import build_corpus  # noqa: E402
from sparrow.data.text import train_val_split  # noqa: E402
from sparrow.model.config import SparrowConfig  # noqa: E402
from sparrow.model.gpt import Sparrow  # noqa: E402
from sparrow.tokenizer.bpe import BPETokenizer  # noqa: E402

run = ROOT / "runs" / "sparrow-ch05"
ck = torch.load(run / "sparrow.pt")
model = Sparrow(SparrowConfig(**ck["cfg"])).eval()
model.load_state_dict(ck["state"])
tok = BPETokenizer.load(run / "tokenizer.json")

prompts = {"rare first token": "Work order ",
           "frequent first token": " minutes. Unit returned to service.\nWork order "}
for name, p in prompts.items():
    ids = tok.encode(p)
    print(f"--- {name}: {[tok.vocab[i].decode() for i in ids]}")
    torch.manual_seed(0)
    out = model.generate(torch.tensor([ids]), 60, temperature=0.8, top_k=40)
    print(repr(tok.decode(out[0].tolist())))

# How often does each prompt's first token start a training window in practice?
ids = tok.encode(build_corpus(10000))
train, _ = train_val_split(ids)
counts = Counter(train.tolist())
for name, p in prompts.items():
    first = tok.encode(p)[0]
    print(f"{name}: first token {tok.vocab[first].decode()!r} occurs {counts[first]:,} times "
          f"in {len(train):,} training tokens")

# Temperature: entropy of the next-token distribution after a fixed context
for tail in ["39937 (Leeds). The ", "39937 (Leeds). The"]:  # trailing space vs none
    ctx = torch.tensor([tok.encode(prompts["frequent first token"] + tail)])
    with torch.no_grad():
        p = F.softmax(model(ctx)[0][0, -1], -1)
    top = p.topk(3)
    print(f"context ends {tail[-4:]!r}: top 3 "
          + ", ".join(f"{tok.vocab[i].decode()!r} {v:.2f}" for v, i in zip(top.values.tolist(), top.indices.tolist())))
ctx = torch.tensor([tok.encode(prompts["frequent first token"] + "39937")])  # next: one of 4 depot tokens
with torch.no_grad():
    logits = model(ctx)[0][0, -1]
for t in [0.5, 0.8, 1.0, 1.5]:
    p = F.softmax(logits / t, -1)
    top = p.topk(3)
    print(f"T={t}: entropy {-(p * p.clamp_min(1e-12).log()).sum():.3f} nats | top 3 "
          + ", ".join(f"{tok.vocab[i].decode()!r} {v:.2f}" for v, i in zip(top.values.tolist(), top.indices.tolist())))
