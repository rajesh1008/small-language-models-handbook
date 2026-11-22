"""Toy QAT: PTQ vs a careful STE fit vs a too-large learning rate vs an 8-bit warmup.

Seed 0, 4-bit signed grid (-4..3). Labelled as a toy. Not a 135M task row.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from sparrow.quant.qat import train_fake_quant_linear


def plant(seed=0, out=8, inn=16, n=64):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(out, inn, generator=g)
    x = torch.randn(n, inn, generator=g)
    return w, x


def main():
    w, x = plant()
    rows = []
    _, careful = train_fake_quant_linear(w, x, steps=300, lr=3e-4, warmup_steps=0, qmin=-4, qmax=3, seed=0)
    rows.append({"method": "qat_lr_3e-4_no_warmup", "ptq_mse": careful.ptq_mse, "qat_mse": careful.qat_mse, **careful.__dict__})
    _, hot = train_fake_quant_linear(w, x, steps=300, lr=1e-3, warmup_steps=0, qmin=-4, qmax=3, seed=0)
    rows.append({"method": "qat_lr_1e-3_no_warmup", "ptq_mse": hot.ptq_mse, "qat_mse": hot.qat_mse, **hot.__dict__})
    _, warm = train_fake_quant_linear(w, x, steps=300, lr=3e-4, warmup_steps=100, qmin=-4, qmax=3, seed=0)
    rows.append({"method": "qat_lr_3e-4_warmup_100_at_8bit", "ptq_mse": warm.ptq_mse, "qat_mse": warm.qat_mse, **warm.__dict__})
    out = {
        "seed": 0,
        "shape": {"out": 8, "in": 16, "n": 64},
        "grid": {"qmin": -4, "qmax": 3},
        "label": "toy",
        "rows": rows,
    }
    Path("results-35a-toy.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
