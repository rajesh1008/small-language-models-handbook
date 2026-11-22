"""Show the classic zero-point bug: dequantising as s*q instead of s*(q-z)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sparrow.quant.affine import from_minmax


def main():
    x = torch.tensor([-1.5, -0.2, 0.0, 0.4, 2.0])
    aff = from_minmax(float(x.min()), float(x.max()), symmetric=False)
    q = aff.quantise(x)
    good = aff.dequantise(q)
    bad = aff.scale * q.to(torch.float32)  # forgot minus z
    report = {
        "scale": aff.scale,
        "zero": aff.zero,
        "q": [int(v) for v in q],
        "x": [float(v) for v in x],
        "good": [float(v) for v in good],
        "bad_forgot_zero": [float(v) for v in bad],
        "mse_good": float((x - good).pow(2).mean()),
        "mse_bad": float((x - bad).pow(2).mean()),
        "zero_recovered_good": float(good[2]),
        "zero_recovered_bad": float(bad[2]),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
