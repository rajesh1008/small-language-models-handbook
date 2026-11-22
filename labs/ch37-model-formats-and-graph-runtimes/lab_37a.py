"""Lab 37a: op coverage of a 135M ONNX export, if Lab 32c has written one.

If the export is missing, writes a waiting status and exits 0 so the queue can
retry later. Uses the peft venv. Writes results-37a.json (separate from the toy).
"""
from __future__ import annotations

import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CH32 = HERE.parent / "ch32-ptq-and-calibration"
sys.path.insert(0, str(HERE))
from export_onnx import coverage_gap, list_ops  # noqa: E402

# A modest CPU set that includes Q/DQ, so a successful static INT8 graph can pass,
# while a truly exotic fused node would still show up.
CPU_SET = {
    "Add", "Mul", "MatMul", "Gemm", "Identity", "Constant", "Reshape", "Transpose",
    "Squeeze", "Unsqueeze", "Concat", "Split", "Slice", "Gather", "Shape", "Cast",
    "Softmax", "Sigmoid", "Tanh", "Relu", "Gelu", "Erf", "Pow", "Sqrt", "Div", "Sub",
    "ReduceMean", "ReduceMax", "LayerNormalization", "SkipLayerNormalization",
    "QuantizeLinear", "DequantizeLinear", "DynamicQuantizeLinear",
    "Where", "Equal", "Not", "And", "Expand", "Range", "Unsqueeze", "ConstantOfShape",
    "Attention", "MultiHeadAttention", "RotaryEmbedding", "RMSNormalization",
}


def main():
    candidates = [
        CH32 / "runs/lab32c/masked-135m-fp32.onnx",
        CH32 / "runs/lab32c/masked-135m-dyn-int8.onnx",
        CH32 / "runs/lab32c/masked-135m-static-int8.onnx",
    ]
    present = [p for p in candidates if p.exists()]
    if not present:
        report = {"status": "waiting", "reason": "no 135M ONNX export yet (Lab 32c)", "paths": [str(p) for p in candidates]}
        (HERE / "results-37a.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        return
    graphs = {p.name: coverage_gap(p, CPU_SET) for p in present}
    report = {"status": "ok", "supported_spec": sorted(CPU_SET), "graphs": graphs,
              "note": "Coverage against a documented CPU-ish set, not a claim about every ORT build."}
    (HERE / "results-37a.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: {kk: vv for kk, vv in g.items() if kk != "supported_spec"} for k, g in graphs.items()}, indent=2)[:3000])


if __name__ == "__main__":
    main()
