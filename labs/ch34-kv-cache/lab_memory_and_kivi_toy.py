"""Exact SmolLM2-135M cache sizes, plus a planted KIVI-style reconstruction toy.

The memory table is integer arithmetic from the official 135M config.
The reconstruction numbers are a toy, seed 0, and are not a needle score.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from kv_quant import (
    SMOLLM2_135M,
    kivi_style,
    quantise_along,
    reconstruction_report,
    smollm2_cache_bytes,
)
from sparrow.quant.affine import from_minmax


def memory_table():
    tokens = [512, 2048, 4096, 8192, 16384]
    bits = [16, 8, 4]
    rows = []
    for t in tokens:
        row = {"tokens": t}
        for b in bits:
            row[f"bytes_{b}bit"] = smollm2_cache_bytes(t, b)
        rows.append(row)
    return {
        "model": SMOLLM2_135M,
        "bytes_per_token": {str(b): smollm2_cache_bytes(1, b) for b in bits},
        "rows": rows,
    }


def planted_layer(seed=0, heads=3, seq=64, hd=64):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(heads, 4, hd, generator=g) * 0.5
    k = torch.randn(heads, seq, hd, generator=g) * 0.4
    v = torch.randn(heads, seq, hd, generator=g) * 0.4
    # loud key channels, milder values
    k[:, :, 0:2] *= 7.0
    v[0, 0:3, :] *= 5.0  # a few loud value tokens
    return q, k, v


def method_rows(q, k, v, bits=4):
    qmax = (1 << (bits - 1)) - 1
    qmin = -(1 << (bits - 1))
    # per-tensor (shared scale on whole K, whole V)
    def tensor_snap(x):
        aff = from_minmax(float(x.min()), float(x.max()), qmin=qmin, qmax=qmax, symmetric=True)
        return aff.dequantise(aff.quantise(x))

    k_t, v_t = tensor_snap(k), tensor_snap(v)
    k_c, _ = quantise_along(k, axis=2, qmin=qmin, qmax=qmax)
    v_tok, _ = quantise_along(v, axis=1, qmin=qmin, qmax=qmax)
    k_kivi, v_kivi = kivi_style(k, v, bits=bits, residual_tokens=0)
    k_win, v_win = kivi_style(k, v, bits=bits, residual_tokens=8)
    rows = [
        {"method": "per_tensor", **reconstruction_report(q, k, v, k_t, v_t)},
        {"method": "k_channel_v_token", **reconstruction_report(q, k, v, k_c, v_tok)},
        {"method": "kivi_no_window", **reconstruction_report(q, k, v, k_kivi, v_kivi)},
        {"method": "kivi_window_8", **reconstruction_report(q, k, v, k_win, v_win)},
    ]
    return {"seed": 0, "bits": bits, "shape": {"heads": int(k.shape[0]), "seq": int(k.shape[1]), "head_dim": int(k.shape[2])}, "label": "toy", "rows": rows}


def main():
    mem = memory_table()
    q, k, v = planted_layer()
    toy = method_rows(q, k, v, bits=4)
    out = {"memory": mem, "toy": toy}
    Path("results-34a-toy.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
