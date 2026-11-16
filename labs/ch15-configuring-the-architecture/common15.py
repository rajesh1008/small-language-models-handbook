"""Shared helpers for the Chapter 15 labs: corpus, encoders and a short fixed-budget training run."""
import json, math, os, sys, time
from pathlib import Path

os.environ.setdefault("RAYON_NUM_THREADS", "2")
import torch

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "labs/ch14-training-a-tokenizer"))
from common14 import splits  # noqa: E402
from sparrow.model.config import SparrowConfig, param_count  # noqa: E402
from sparrow.model.gpt import Sparrow  # noqa: E402

torch.set_num_threads(int(os.environ.get("LAB_THREADS", "3")))


def corpus():
    """Training text (web + work orders) and a held-out text of the same mixture."""
    train, test = splits()
    tr = "\n".join(train["web"][:1500] + train["notes"][:2500])
    te = "\n".join(test["web"][:120] + test["notes"][:300])
    return tr, te


def train_run(cfg: SparrowConfig, tr: torch.Tensor, te: torch.Tensor, n_bytes: int, steps=600, bs=16,
              lr=3e-3, seed=0, log=None):
    """Same recipe for every shape: AdamW, warm-up then cosine, clip 1.0. Returns bits per held-out byte."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    m = Sparrow(cfg)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    T = cfg.context_length
    t0 = time.time()
    for step in range(steps):
        for grp in opt.param_groups:
            grp["lr"] = lr * min(1.0, (step + 1) / 40) * (0.1 + 0.45 * (1 + math.cos(math.pi * step / steps)))
        ix = torch.randint(len(tr) - T - 1, (bs,), generator=g)
        x = torch.stack([tr[i:i + T] for i in ix]); y = torch.stack([tr[i + 1:i + T + 1] for i in ix])
        _, loss = m(x, y)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if log and step % 100 == 0:
            print(f"  step {step} loss {loss.item():.3f}", flush=True)
    secs = time.time() - t0
    m.eval()
    nats, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(te) - 1, T):
            x, y = te[i:i + T][None], te[i + 1:i + T + 1][None]
            x = x[:, :y.shape[1]]
            _, l = m(x, y)
            nats += l.item() * y.numel(); n += y.numel()
    return {"bits_per_byte": round(nats / math.log(2) / n_bytes, 3), "seconds": round(secs),
            "ms_per_step": round(secs / steps * 1000), "params": m.num_params()}
