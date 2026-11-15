"""Lab 14b: padding, packing and a loss that improves by predicting padding.

Part 1 (arithmetic): token lengths of real documents under Sparrow's BPE-8192, and how much of each
batch is padding under four batching strategies, with a 512-token context.
Part 2 (failure and recovery): train a tiny Sparrow on padded batches with and without masking the pad
positions out of the loss, then score both on real tokens only.
Usage: python packing.py
"""
import random, sys
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from common14 import splits, HERE, ROOT
from sparrow.model.config import SparrowConfig
from sparrow.model.gpt import Sparrow

torch.set_num_threads(2)
CTX, BS = 512, 16
tok = Tokenizer.from_file(str(HERE / "tok-bpe-8192.json"))
EOT, PAD = tok.token_to_id("<|endoftext|>"), tok.token_to_id("<|pad|>")
train, test = splits()
rng = random.Random(14)
docs = train["web"][:1500] + train["wiki"] + ["\n".join(train["notes"][i:i + 5]) for i in range(0, 1500, 5)]
rng.shuffle(docs)
ids = [tok.encode(d).ids + [EOT] for d in docs]
L = sorted(len(x) for x in ids)
print(f"{len(ids)} documents; tokens: median {L[len(L) // 2]}, p90 {L[int(.9 * len(L))]}, max {L[-1]}; "
      f"longer than {CTX}: {sum(l > CTX for l in L) / len(L):.0%}")


def stats(name, batches, total_real):
    slots = sum(len(b) * max(len(s) for s in b) if name != "packed" else len(b) * CTX for b in batches)
    print(f"{name:<22} batches {len(batches):>4} | padding {1 - total_real / slots:6.1%}")


trunc = [x[:CTX] for x in ids]
real = sum(len(x) for x in trunc)
lost = sum(len(x) for x in ids) - real
print(f"truncating each document to {CTX} tokens discards {lost:,} of {sum(len(x) for x in ids):,} tokens ({lost / sum(len(x) for x in ids):.0%})")
order = trunc[:]
stats("pad, random order", [order[i:i + BS] for i in range(0, len(order), BS)], real)
srt = sorted(trunc, key=len)
stats("pad, length-sorted", [srt[i:i + BS] for i in range(0, len(srt), BS)], real)
# packing: concatenate everything (no truncation loss) and cut into full windows
stream = [t for x in ids for t in x]
windows = len(stream) // CTX
cross = sum(EOT in stream[i * CTX:(i + 1) * CTX - 1] for i in range(windows)) / windows
print(f"{'packed (concat+chunk)':<22} windows {windows:>4} | padding   0.0% | windows spanning a document boundary {cross:.0%}")
# best-fit decreasing: whole documents into bins (documents > CTX are split into CTX pieces first)
pieces = sorted((x[i:i + CTX] for x in ids for i in range(0, len(x), CTX)), key=len, reverse=True)
bins = []
for p in pieces:
    for b in bins:
        if b[0] + len(p) <= CTX:
            b[0] += len(p); b[1] += 1
            break
    else:
        bins.append([len(p), 1])
print(f"{'best-fit packing':<22} windows {len(bins):>4} | padding {1 - sum(b[0] for b in bins) / (len(bins) * CTX):6.1%} "
      f"| documents split only when longer than {CTX}")

# ---- Part 2: the padding loss failure ----
notes = [tok.encode(n).ids + [EOT] for n in train["notes"]]
held = [tok.encode(n).ids + [EOT] for n in test["notes"]]
C2 = 64


def padded_batch(pool, g):
    rows = [pool[i] for i in torch.randint(len(pool), (32,), generator=g).tolist()]
    x = torch.full((32, C2 + 1), PAD)
    for r, s in enumerate(rows):
        x[r, :min(len(s), C2 + 1)] = torch.tensor(s[:C2 + 1])
    return x[:, :-1], x[:, 1:]


def run(mask):
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    m = Sparrow(SparrowConfig(vocab_size=tok.get_vocab_size(), context_length=C2, d_model=64, n_layers=2, n_heads=4))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for step in range(200):
        x, y = padded_batch(notes, g)
        logits, _ = m(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                               ignore_index=PAD if mask else -100)
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        g2 = torch.Generator().manual_seed(1)
        x, y = padded_batch(held, g2)
        logits, _ = m(x)
        flat = logits.reshape(-1, logits.size(-1))
        all_pos = F.cross_entropy(flat, y.reshape(-1)).item()
        real_only = F.cross_entropy(flat, y.reshape(-1), ignore_index=PAD).item()
        share = (y == PAD).float().mean().item()
    return loss.item(), all_pos, real_only, share


for label, mask in (("failure: pads in the loss", False), ("recovery: pads masked", True)):
    tr, allp, realp, share = run(mask)
    print(f"{label:<28} train loss {tr:.3f} | held-out loss, all positions {allp:.3f} | "
          f"real tokens only {realp:.3f} | pad share of targets {share:.0%}")
