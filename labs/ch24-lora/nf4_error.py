"""How much does 4-bit storage damage a real model's weights? (Chapter 24)

For every attention and MLP projection of a checkpoint, quantise the weight three ways with absmax blocks of 64:
uniform 4-bit, NF4, and NF4 with double-quantised scales. Report relative Frobenius error and bits per weight.
Light: one matrix at a time on the CPU, no model is built.

    python3 nf4_error.py HuggingFaceTB/SmolLM2-135M --out results-nf4-error.json
"""
import argparse
import json
import re
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sparrow.adapt.nf4 import NF4, NF4Weight, dequantise_blocks, quantise_blocks  # noqa: E402

from delta_rank import PAT, weights  # noqa: E402

UNIFORM4 = torch.linspace(-1.0, 1.0, 16)


def rel(a, b):
    return float((a - b).norm() / b.norm())


def one(w, block=64):
    flat = w.float().reshape(-1)
    pad = (-flat.numel()) % block
    f = torch.cat([flat, flat.new_zeros(pad)])
    uni = dequantise_blocks(*quantise_blocks(f, UNIFORM4, block), UNIFORM4, block)[: flat.numel()]
    nf = dequantise_blocks(*quantise_blocks(f, NF4, block), NF4, block)[: flat.numel()]
    dq = NF4Weight(w, block=block, double=True)
    return {"uniform4": rel(uni, flat), "nf4": rel(nf, flat),
            "nf4_dq": rel(dq.dequantise().reshape(-1), flat), "bits_dq": dq.bits_per_weight()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--out", default="results-nf4-error.json")
    a = ap.parse_args(argv)
    torch.set_num_threads(2)
    rows = {}
    for name, w in weights(a.src).items():
        m = PAT.search(name)
        if m:
            rows.setdefault(m.group(3), []).append(one(w))
    summary = {k: {f: round(statistics.mean(r[f] for r in v), 4) for f in v[0]} for k, v in rows.items()}
    out = {"src": a.src, "block": 64, "matrices": sum(len(v) for v in rows.values()), "by_projection": summary}
    Path(a.out).write_text(json.dumps(out, indent=1))
    for k, v in summary.items():
        print(f"{k:5s} uniform4 {v['uniform4']:.4f}  nf4 {v['nf4']:.4f}  nf4+dq {v['nf4_dq']:.4f}  bits {v['bits_dq']:.3f}")


if __name__ == "__main__":
    main()
