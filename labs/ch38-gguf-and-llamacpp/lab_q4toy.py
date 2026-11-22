#!/usr/bin/env python3
"""Teaching Q4_0-style block canary. Not a 135M result."""
import json
from pathlib import Path
import numpy as np

def q4_0_block(v):
    amax = float(np.max(np.abs(v)))
    scale = amax / 7.0 if amax > 0 else 1.0
    q = np.clip(np.round(v / scale), -8, 7).astype(np.int8)
    rec = q.astype(np.float32) * scale
    return scale, rec

def main():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, size=(8, 32)).astype(np.float32)
    recs, scales, mses, maxabs = [], [], [], []
    for row in x:
        s, rec = q4_0_block(row)
        scales.append(s)
        recs.append(rec)
        mses.append(float(np.mean((row - rec) ** 2)))
        maxabs.append(float(np.max(np.abs(row - rec))))
    out = {
        "seed": 0,
        "blocks": 8,
        "block_size": 32,
        "levels": "int -8..7, scale=amax/7",
        "mse_mean": float(np.mean(mses)),
        "mse_max": float(np.max(mses)),
        "max_abs_err_mean": float(np.mean(maxabs)),
        "max_abs_err_max": float(np.max(maxabs)),
        "scale_min": float(np.min(scales)),
        "scale_max": float(np.max(scales)),
        "bytes_per_block_payload": 18,
        "payload_bytes_8_blocks": 144,
        "fp32_bytes_8_blocks": 1024,
        "label": "toy, not a 135M Fieldnote rate",
    }
    dest = Path(__file__).resolve().parent / "results-38-q4toy.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
