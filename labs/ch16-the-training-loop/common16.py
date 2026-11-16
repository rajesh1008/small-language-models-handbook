"""Shared helpers for the Chapter 16 labs: a byte-level corpus and batch function for sparrow.train.loop."""
import json, os, sys
from pathlib import Path

import torch

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "labs/ch15-configuring-the-architecture"))
torch.set_num_threads(int(os.environ.get("LAB_THREADS", "2")))
from sparrow.model.config import SparrowConfig  # noqa: E402
from sparrow.model.gpt import Sparrow  # noqa: E402
from sparrow.train.loop import TrainConfig, train  # noqa: E402

CACHE = HERE / "corpus-bytes.pt"


def data():
    if CACHE.exists():
        return torch.load(CACHE)
    from common15 import corpus
    tr, te = corpus()
    d = {"train": torch.tensor(list(tr.encode()), dtype=torch.long), "test": torch.tensor(list(te.encode()), dtype=torch.long)}
    torch.save(d, CACHE)
    return d


def batcher(stream, ctx=128):
    def get_batch(n, g):
        ix = torch.randint(len(stream) - ctx - 1, (n,), generator=g)
        return torch.stack([stream[i:i + ctx] for i in ix]), torch.stack([stream[i + 1:i + ctx + 1] for i in ix])
    return get_batch


def model(seed=0, **kw):
    torch.manual_seed(seed)
    base = dict(vocab_size=256, context_length=128, d_model=128, n_layers=4, n_heads=4)
    return Sparrow(SparrowConfig(**{**base, **kw}))


@torch.no_grad()
def held_out(m, stream, ctx=128, n=24):
    m.eval()
    g = torch.Generator().manual_seed(0)
    x, y = batcher(stream, ctx)(n, g)
    _, l = m(x, y)
    m.train()
    return round(l.item(), 4)


def dump(rows, name):
    (HERE / name).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
