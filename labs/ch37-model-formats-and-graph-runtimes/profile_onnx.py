"""Teaching profiler: time an ONNX Runtime session on a named graph and inputs.

A 135M heatmap is Lab 37b, queued, not invented. This helper records provider,
wall time, and peak RSS for a graph you already have.
"""
from __future__ import annotations

import os
import resource
import time
from pathlib import Path


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def profile(path: Path, feeds: dict, runs: int = 20, warmup: int = 3, threads: int | None = None) -> dict:
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads or int(os.environ.get("THREADS", "3"))
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    # warmup
    for _ in range(warmup):
        sess.run(None, feeds)
    t0 = time.perf_counter()
    for _ in range(runs):
        sess.run(None, feeds)
    elapsed = time.perf_counter() - t0
    return {
        "path": str(path),
        "providers": sess.get_providers(),
        "runs": runs,
        "warmup": warmup,
        "seconds_total": elapsed,
        "seconds_per_run": elapsed / max(runs, 1),
        "peak_rss_gb": round(peak_rss_gb(), 4),
        "label": "teaching-profile",
        "note": "Stopwatch on a named graph, not a 135M Fieldnote decode rate.",
    }
