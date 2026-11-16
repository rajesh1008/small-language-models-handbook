"""Chapter 23: shared pieces for the encoder and decoder fine-tuning scripts."""
import json
import math
import time
from pathlib import Path

import torch

from metrics import accuracy, confusion, ece, macro_f1, per_class
from route_data import LABELS

HERE = Path(__file__).resolve().parent


def jl(p):
    return [json.loads(line) for line in open(p)]


def lr_at(step, total, peak, warmup_frac=0.1):
    """Linear warm-up to `peak` over the first 10% of steps, then linear decay to zero."""
    w = max(1, int(total * warmup_frac))
    if step < w:
        return peak * (step + 1) / w
    return peak * max(0.0, (total - step) / max(1, total - w))


def batches(rows, bs, rng=None):
    idx = list(range(len(rows)))
    if rng is not None:
        rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        yield [rows[j] for j in idx[i:i + bs]]


def report(gold, pred, conf):
    correct = [g == p for g, p in zip(gold, pred)]
    return {"accuracy": round(accuracy(gold, pred), 4), "macro_f1": round(macro_f1(gold, pred, LABELS), 4),
            "ece": round(ece(conf, correct), 4),
            "per_class": {k: {m: round(v, 3) for m, v in d.items()} for k, d in per_class(gold, pred, LABELS).items()},
            "confusion": confusion(gold, pred, LABELS)}


def class_weights(rows):
    """Inverse-frequency weights, normalised to mean 1 over the labels: w_c = N / (K * n_c)."""
    n = len(rows)
    counts = {lab: sum(r["label"] == lab for r in rows) for lab in LABELS}
    return torch.tensor([n / (len(LABELS) * max(1, counts[lab])) for lab in LABELS])


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


def softmax_conf(logits):
    p = torch.softmax(logits.float(), -1)
    c, i = p.max(-1)
    return c.tolist(), i.tolist()


def isfinite(x):
    return not (math.isnan(x) or math.isinf(x))
