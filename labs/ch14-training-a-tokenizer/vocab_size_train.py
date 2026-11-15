"""Lab 14d: what vocabulary size does to a tiny model at fixed compute.

Same Sparrow core (d_model 64, 2 layers), same steps, same tokens per step, four vocabularies:
raw bytes (256) and Sparrow BPE at 1,024, 4,096 and 16,384. Scored in bits per byte on held-out text, so
tokenizers with different token lengths are compared fairly. Usage: python vocab_size_train.py
"""
import json, math, time
import torch
from tokenizers import Tokenizer

from common14 import splits, HERE
from sparrow.model.config import SparrowConfig
from sparrow.model.gpt import Sparrow
from sparrow.tokenizer.train import train_tokenizer

torch.set_num_threads(2)
train, test = splits()
tr_text = "\n".join(train["web"][:1200] + train["notes"][:2000])
te_text = "\n".join(test["web"][:100] + test["notes"][:200])
n_bytes = len(te_text.encode())


def encoder(v):
    if v == 256:
        return lambda t: list(t.encode())
    path = HERE / f"tok-bpe-{v}.json"
    tok = Tokenizer.from_file(str(path)) if path.exists() else train_tokenizer(iter(train["web"]), v)
    return lambda t: tok.encode(t).ids


rows = []
for v in (256, 1024, 4096, 16384):
    enc = encoder(v)
    tr, te = torch.tensor(enc(tr_text)), torch.tensor(enc(te_text))
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    cfg = SparrowConfig(vocab_size=max(v, int(tr.max()) + 1), context_length=128, d_model=64, n_layers=2, n_heads=4)
    m = Sparrow(cfg)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.1)
    t0 = time.time()
    for step in range(300):
        ix = torch.randint(len(tr) - 129, (32,), generator=g)
        x = torch.stack([tr[i:i + 128] for i in ix]); y = torch.stack([tr[i + 1:i + 129] for i in ix])
        _, loss = m(x, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval()
    with torch.no_grad():                     # total nats over the whole held-out stream, in 128-token windows
        nats = 0.0
        for i in range(0, len(te) - 1, 128):
            x, y = te[i:i + 128][None], te[i + 1:i + 129][None]
            if y.numel() < x.numel():
                x = x[:, :y.numel()]
            _, l = m(x, y)
            nats += l.item() * y.numel()
    emb = cfg.vocab_size * 64
    row = {"vocab": v, "params": m.num_params(), "emb_share": round(emb / m.num_params(), 3),
           "train_tokens_bytes": round(len(tr_text.encode()) / len(tr), 2),
           "bits_per_byte": round(nats / math.log(2) / n_bytes, 3), "seconds": round(time.time() - t0)}
    rows.append(row)
    print(json.dumps(row), flush=True)
(HERE / "results-vocab-size.json").write_text(json.dumps(rows, indent=1))
