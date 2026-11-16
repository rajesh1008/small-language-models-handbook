"""Training-run instruments: log rows to JSONL and, optionally, Weights & Biases; raise alerts (Chapter 16).

Rules are deliberately simple and explainable. Each returns a message or None for the newest row.
"""
import json, math, os
from collections import deque


class Monitor:
    def __init__(self, path=None, project=None, config=None, window=50, fp16=False):
        self.f = open(path, "a") if path else None
        self.rows = deque(maxlen=window)
        self.fp16 = fp16
        self.wb = None
        if project and os.environ.get("WANDB_MODE") != "disabled":
            try:
                import wandb
                self.wb = wandb.init(project=project, config=config or {}, mode=os.environ.get("WANDB_MODE", "offline"))
            except ImportError:
                self.wb = None

    def log(self, row: dict) -> list[str]:
        self.rows.append(row)
        alerts = [a for a in (rule(self) for rule in RULES) if a]
        row = {**row, "alerts": alerts}
        if self.f:
            self.f.write(json.dumps(row) + "\n"); self.f.flush()
        if self.wb:
            self.wb.log({k: v for k, v in row.items() if isinstance(v, (int, float))}, step=row["step"])
        return alerts


def _num(v):
    return v if isinstance(v, (int, float)) and math.isfinite(v) else None


def non_finite(m):
    r = m.rows[-1]
    if _num(r.get("loss")) is None or ("grad_norm" in r and _num(r["grad_norm"]) is None):
        return f"step {r['step']}: non-finite loss or gradient"


def activation_headroom(m):
    r = m.rows[-1]
    a = _num(r.get("max_activation"))
    if m.fp16 and a is not None and a > 0.5 * 65504:
        return f"step {r['step']}: activation {a:.0f} above half of fp16's largest value"


def grad_norm_spike(m):
    g = [_num(r.get("grad_norm")) for r in m.rows]
    g = [x for x in g if x is not None]
    if len(g) < 20:
        return None
    hist, now = g[:-1], g[-1]
    mu = sum(hist) / len(hist)
    sd = (sum((x - mu) ** 2 for x in hist) / len(hist)) ** 0.5
    if sd > 0 and now > mu + 6 * sd:
        return f"step {m.rows[-1]['step']}: gradient norm {now:.2f} is >6 standard deviations above the window mean"


def skipped_fraction(m):
    s = [r.get("skipped", False) for r in m.rows]
    if len(s) >= 20 and sum(s) / len(s) > 0.1:
        return f"step {m.rows[-1]['step']}: {sum(s)}/{len(s)} recent steps skipped"


def throughput_drop(m):
    t = [_num(r.get("tokens_per_s")) for r in m.rows]
    t = [x for x in t if x]
    if len(t) >= 20 and t[-1] < 0.5 * sorted(t)[len(t) // 2]:
        return f"step {m.rows[-1]['step']}: throughput {t[-1]:.0f} tokens/s is under half the recent median"


RULES = [non_finite, activation_headroom, grad_norm_spike, skipped_fraction, throughput_drop]
