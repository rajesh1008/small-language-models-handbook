"""Lab 37b: a labelled ORT profile of the 135M fp32 graph if present, else the Linear canary.

Writes results-37b.json. A Linear profile is labelled a toy and is not a 135M heatmap.
"""
from __future__ import annotations

import json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CH32 = HERE.parent / "ch32-ptq-and-calibration"
sys.path.insert(0, str(HERE))
from profile_onnx import profile  # noqa: E402

def main():
    big = CH32 / "runs/lab32c/masked-135m-fp32.onnx"
    toy = CH32 / "canary-linear-fp32.onnx"
    if big.exists():
        # A short dummy prompt of 16 tokens, 4 timed runs.
        feeds = {"input_ids": np.ones((1, 16), dtype=np.int64)}
        rec = profile(big, feeds, runs=4, warmup=1)
        rec["graph"] = "135m-fp32"
        rec["shape"] = [1, 16]
    elif toy.exists():
        import torch
        g = torch.Generator().manual_seed(0)
        x = torch.randn(2, 8, generator=g).numpy()
        rec = profile(toy, {"x": x}, runs=50, warmup=5)
        rec["graph"] = "canary-linear-fp32"
        rec["label"] = "teaching-profile-toy"
    else:
        rec = {"status": "waiting", "reason": "no ONNX graph to profile"}
    (HERE / "results-37b.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps(rec, indent=2)[:2000])


if __name__ == "__main__":
    main()
