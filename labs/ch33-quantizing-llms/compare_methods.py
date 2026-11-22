"""Toy comparison of RTN, GPTQ, AWQ, a Hadamard rotation, and HQQ.

This is a planted linear layer, not a 135M Fieldnote run. Numbers it writes
are labelled toys. A later Lab 33a should beat Chapter 32's plain absmax row
on the same artefact, the same set, and the same grain; this file does not
invent that row.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from sparrow.quant.gptq import (
    apply_awq_scales,
    awq_channel_scales,
    gptq_weight,
    hqq_fit,
    rotate_weight_and_acts,
    rtn_weight,
)


def output_mse(w, wq, x) -> float:
    y = x.float() @ w.float().T
    yhat = x.float() @ wq.float().T
    return float(((y - yhat) ** 2).mean())


def weight_mse(w, wq) -> float:
    return float(((w.float() - wq.float()) ** 2).mean())


def plant(seed: int = 0, n: int = 128, inn: int = 32, out: int = 16):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, inn, generator=g) * 0.3
    x[:8, 0] = 4.0
    x[:8, 1] = -3.5
    w = torch.randn(out, inn, generator=g) * 0.5
    w[:, 0] *= 6.0
    w[:, 1] *= 6.0
    return w, x


def evaluate(name: str, w, wq, x_cal, x_val, quantised=None) -> dict:
    # unique_codes is counted on the tensor that actually sits on the integer grid,
    # which is not always the effective weight in the original basis (AWQ, rotations).
    grid = quantised if quantised is not None else wq
    return {
        "method": name,
        "weight_mse": weight_mse(w, wq),
        "output_mse_cal": output_mse(w, wq, x_cal),
        "output_mse_val": output_mse(w, wq, x_val),
        "unique_codes": int(grid.unique().numel()),
    }


def run(seed: int, bits: int, group_size: int) -> dict:
    qmax = (1 << (bits - 1)) - 1
    qmin = -(1 << (bits - 1))
    w, x_cal = plant(seed=seed)
    g = torch.Generator().manual_seed(seed + 99)
    # held-out: same plant shape, fresh draws, same spike columns
    x_val = torch.randn(x_cal.shape, generator=g) * 0.3
    x_val[:8, 0] = 4.0
    x_val[:8, 1] = -3.5

    rows = []
    rtn, _, _ = rtn_weight(w, group_size=group_size, qmin=qmin, qmax=qmax, symmetric=True)
    rows.append(evaluate("rtn", w, rtn, x_cal, x_val))

    gptq = gptq_weight(w, x_cal, group_size=group_size, qmin=qmin, qmax=qmax, symmetric=True)
    rows.append(evaluate("gptq", w, gptq.weight, x_cal, x_val))

    s = awq_channel_scales(x_cal, w, alpha=0.5)
    w_awq, x_awq = apply_awq_scales(w, x_cal, s)
    rtn_awq, _, _ = rtn_weight(w_awq, group_size=group_size, qmin=qmin, qmax=qmax, symmetric=True)
    # serve: x / s, Wq'  so recover W-side as Wq' / s? y = (x/s) @ (W*s).T = x @ W.T
    # stored weight is Wq_awq (quantised W*s); at serve, activations are divided by s.
    # For a fair product on the original X, de-scale the weight: W_eff = Wq_awq / s
    # Wait: y = (x/s) @ Wq.T = x @ (Wq / s).T, so W_eff = Wq / s.
    w_eff = rtn_awq / s.reshape(1, -1)
    rows.append(evaluate("awq_rtn", w, w_eff, x_cal, x_val, quantised=rtn_awq))

    w_rot, x_rot, q = rotate_weight_and_acts(w, x_cal)
    rtn_rot, _, _ = rtn_weight(w_rot, group_size=group_size, qmin=qmin, qmax=qmax, symmetric=True)
    # y = x_rot @ Wq_rot.T = (x @ Q) @ Wq_rot.T = x @ (Wq_rot @ Q.T).T
    w_eff = rtn_rot @ q.T
    rows.append(evaluate("rotate_rtn", w, w_eff, x_cal, x_val, quantised=rtn_rot))

    gptq_rot = gptq_weight(w_rot, x_rot, group_size=group_size, qmin=qmin, qmax=qmax, symmetric=True)
    w_eff = gptq_rot.weight @ q.T
    rows.append(evaluate("rotate_gptq", w, w_eff, x_cal, x_val, quantised=gptq_rot.weight))

    hqq, _, _ = hqq_fit(w, group_size=group_size, qmin=qmin, qmax=qmax, symmetric=False, iters=8)
    rows.append(evaluate("hqq", w, hqq, x_cal, x_val))

    return {
        "seed": seed,
        "bits": bits,
        "qmin": qmin,
        "qmax": qmax,
        "group_size": group_size,
        "shape": {"out": int(w.shape[0]), "in": int(w.shape[1]), "n_cal": int(x_cal.shape[0])},
        "label": "toy",
        "rows": rows,
        "gptq_beats_rtn_cal": gptq.output_mse_cal < gptq.rtn_output_mse_cal,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results-33a-toy.json"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bits", type=int, default=4)
    p.add_argument("--group-size", type=int, default=32)
    args = p.parse_args()
    result = run(args.seed, args.bits, args.group_size)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
