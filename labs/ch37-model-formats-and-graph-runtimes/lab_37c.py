"""Lab 37c: I/O-bound vs unbound timing on the Linear canary (always) and 135M if present.

Writes results-37c.json. The Linear ratio is a toy. Do not promote it as a 135M speedup.
"""
from __future__ import annotations

import json, os, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CH32 = HERE.parent / "ch32-ptq-and-calibration"


def time_pair(path, feeds, runs=30, warmup=5):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(os.environ.get("THREADS", "3"))
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    out_name = sess.get_outputs()[0].name
    in_name = sess.get_inputs()[0].name
    for _ in range(warmup):
        sess.run(None, feeds)
    t0 = time.perf_counter()
    for _ in range(runs):
        sess.run(None, feeds)
    unbound = time.perf_counter() - t0
    # I/O binding
    bind = sess.io_binding()
    # Feed as numpy on CPU
    for k, v in feeds.items():
        bind.bind_cpu_input(k, v)
    bind.bind_output(out_name)
    for _ in range(warmup):
        sess.run_with_iobinding(bind)
    t1 = time.perf_counter()
    for _ in range(runs):
        sess.run_with_iobinding(bind)
    bound = time.perf_counter() - t1
    return {
        "providers": sess.get_providers(),
        "runs": runs,
        "unbound_s": unbound,
        "bound_s": bound,
        "ratio_unbound_over_bound": (unbound / bound) if bound else None,
        "label": "teaching-profile",
    }


def main():
    import torch
    g = torch.Generator().manual_seed(0)
    rows = {}
    toy = CH32 / "canary-linear-fp32.onnx"
    if toy.exists():
        x = torch.randn(8, 8, generator=g).numpy().astype("float32")
        rec = time_pair(toy, {"x": x}, runs=80, warmup=10)
        rec["graph"] = "canary-linear"
        rec["note"] = "Toy Linear on CPU. Copies are tiny; a ratio near 1 is expected."
        rows["canary"] = rec
    big = CH32 / "runs/lab32c/masked-135m-fp32.onnx"
    if big.exists():
        feeds = {"input_ids": np.ones((1, 16), dtype=np.int64)}
        rec = time_pair(big, feeds, runs=4, warmup=1)
        rec["graph"] = "135m-fp32"
        rec["shape"] = [1, 16]
        rows["135m"] = rec
    report = {"rows": rows, "note": "CPU I/O binding. A Linear ratio is not a 135M decode speedup."}
    if not rows:
        report = {"status": "waiting", "reason": "no ONNX graphs"}
    (HERE / "results-37c.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2)[:2500])


if __name__ == "__main__":
    main()
