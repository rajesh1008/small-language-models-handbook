"""Chapter 3: a bigram language model on the Fieldnote corpus, the baseline to beat."""
import argparse
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fieldnote.corpus import build_corpus  # noqa: E402
from sparrow.data.text import get_batch, train_val_split  # noqa: E402
from sparrow.tokenizer.bpe import BPETokenizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--no-shift", action="store_true", help="failure injection: targets = inputs")
args = ap.parse_args()
torch.manual_seed(0)
text = build_corpus(1500)
tok = BPETokenizer()
tok.train(text[:60000], vocab_size=384)
ids = tok.encode(text)
train, val = train_val_split(ids)
V = tok.vocab_size
print(f"chars={len(text):,} tokens={len(ids):,} ratio={len(text)/len(ids):.2f} vocab={V}")
print(f"uniform-guess loss = ln({V}) = {math.log(V):.3f}")


class Bigram(nn.Module):
    def __init__(self, V):
        super().__init__()
        self.table = nn.Embedding(V, V)  # row i = logits for the token after token i

    def forward(self, x, y=None):
        logits = self.table(x)
        loss = None if y is None else F.cross_entropy(logits.view(-1, V), y.view(-1))
        return logits, loss


model = Bigram(V)
opt = torch.optim.AdamW(model.parameters(), lr=0.1)
g = torch.Generator().manual_seed(0)
for step in range(301):
    x, y = get_batch(train, 32, 64, g)
    if args.no_shift:
        y = x  # the bug: predict the token you were just given
    _, loss = model(x, y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 100 == 0:
        with torch.no_grad():
            vx, vy = get_batch(val, 64, 64, g)
            if args.no_shift:
                vy = vx
            print(f"step {step:3d} train {loss.item():.3f} val {model(vx, vy)[1].item():.3f}")

start = torch.tensor([tok.encode("The ")])
out = start
with torch.no_grad():
    for _ in range(30):
        logits, _ = model(out[:, -1:])
        out = torch.cat([out, torch.multinomial(F.softmax(logits[:, -1], -1), 1)], 1)
print("sample:", repr(tok.decode(out[0].tolist())))
