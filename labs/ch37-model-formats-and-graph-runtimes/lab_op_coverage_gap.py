"""Toy: inspect the Chapter 32 Linear canary and report ops against a tiny CPU set.

Not a 135M coverage claim. Writes results-37a-toy.json.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

from export_onnx import UntrustedPickle, coverage_gap, list_ops, refuse_pickle

HERE = Path(__file__).resolve().parent
CH32 = HERE.parent / "ch32-ptq-and-calibration"


def main():
    fp = CH32 / "canary-linear-fp32.onnx"
    qd = CH32 / "canary-qd.onnx"
    # A deliberately tiny supported set, so the gap is a teaching result:
    # MatMul/Gemm may be present; QuantizeLinear is not in this set.
    tiny_cpu = {"Gemm", "MatMul", "Add", "Reshape", "Identity", "Constant"}
    rows = {}
    for name, path in (("linear-fp32", fp), ("qd", qd)):
        if not path.exists():
            rows[name] = {"status": "missing", "path": str(path)}
            continue
        rows[name] = coverage_gap(path, tiny_cpu) if name == "qd" else coverage_gap(path, tiny_cpu)
    # Pickle canary: write a small pickle and confirm the guard trips.
    bad = HERE / "refuse-me.pkl"
    bad.write_bytes(pickle.dumps({"not": "weights"}))
    refused = False
    try:
        refuse_pickle(bad)
    except UntrustedPickle:
        refused = True
    finally:
        bad.unlink(missing_ok=True)
    report = {
        "label": "toy",
        "supported_spec": sorted(tiny_cpu),
        "graphs": rows,
        "pickle_refused": refused,
        "note": "Toy coverage against a deliberately small op set. Not a 135M ORT provider claim.",
    }
    dest = HERE / "results-37a-toy.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    assert refused, "pickle guard failed"
    return report


if __name__ == "__main__":
    main()
