"""Tiny ONNX Q/DQ canary for Chapter 32. Not a Fieldnote complete-record rate.

Compares onnxruntime QuantizeLinear/DequantizeLinear (and a dynamic-quant MatMul)
with sparrow.quant.affine on a planted tensor. Safe to run beside other work:
the graph is a handful of values, not a 135M export.

    /home/box/venvs/peft/bin/python test_onnx_canary.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from sparrow.quant.affine import Affine, from_minmax, error_report  # noqa: E402


def _require_onnx():
    try:
        import onnx  # noqa: F401
        import onnxruntime as ort  # noqa: F401
        from onnxruntime.quantization import quantize_dynamic, QuantType  # noqa: F401
    except ImportError as e:
        raise SystemExit(
            "Need onnx and onnxruntime. This lab is wired for "
            "/home/box/venvs/peft/bin/python, which has both."
        ) from e


def _qd_graph(path: Path, x: np.ndarray, aff: Affine) -> dict:
    """Build a one-tensor Q/DQ graph and compare the dequantised values to Affine."""
    import onnx
    from onnx import helper, TensorProto, numpy_helper
    import onnxruntime as ort

    scale = np.array([aff.scale], dtype=np.float32)
    zero = np.array([aff.zero], dtype=np.int8 if aff.qmin < 0 else np.uint8)
    # ONNX QuantizeLinear uses y = saturating_cast(x / s) + z, close to Affine
    # (Affine uses round(x/s + z)). Confirm against a dump rather than assume.
    x_init = numpy_helper.from_array(x.astype(np.float32), name="x")
    s_init = numpy_helper.from_array(scale, name="s")
    z_init = numpy_helper.from_array(zero, name="z")
    q = helper.make_node("QuantizeLinear", ["x", "s", "z"], ["q"], name="Q")
    dq = helper.make_node("DequantizeLinear", ["q", "s", "z"], ["y"], name="DQ")
    graph = helper.make_graph(
        [q, dq], "qd_canary",
        [],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, list(x.shape))],
        [x_init, s_init, z_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    path.write_bytes(model.SerializeToString())
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    y = sess.run(["y"], {})[0]
    hat = aff.dequantise(aff.quantise(torch.from_numpy(x))).numpy()
    max_abs = float(np.max(np.abs(y - hat)))
    # A last-bit convention mismatch is small; a signedness bug is ~128 * s.
    return {
        "provider": sess.get_providers(),
        "onnx_y_mse_vs_affine": float(np.mean((y - hat) ** 2)),
        "onnx_y_max_abs_vs_affine": max_abs,
        "signedness_shift_bytes_suspect": bool(max_abs > 0.5 * aff.scale * 64),
        "affine_mse": error_report(torch.from_numpy(x), aff)["mse"],
        "scale": aff.scale,
        "zero": aff.zero,
        "qmin": aff.qmin,
        "qmax": aff.qmax,
        "n": int(x.size),
    }


def _dynamic_matmul_canary(path_fp: Path, path_q: Path) -> dict:
    """Export a tiny Linear, apply ORT dynamic Int8 weights, compare products."""
    import torch.nn as nn
    import onnxruntime as ort
    from onnxruntime.quantization import quantize_dynamic, QuantType

    g = torch.Generator().manual_seed(0)
    lin = nn.Linear(8, 4, bias=False)
    with torch.no_grad():
        lin.weight.copy_(torch.randn(4, 8, generator=g) * 0.25)
    lin.eval()
    x = torch.randn(2, 8, generator=g)
    # dynamo=False uses the legacy exporter; either path is a teaching canary.
    torch.onnx.export(
        lin, x, str(path_fp),
        input_names=["x"], output_names=["y"],
        dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}},
        opset_version=13,
        dynamo=False,
    )
    y_pt = lin(x).detach().numpy()
    sess_fp = ort.InferenceSession(str(path_fp), providers=["CPUExecutionProvider"])
    y_fp = sess_fp.run(["y"], {"x": x.numpy()})[0]
    quantize_dynamic(str(path_fp), str(path_q), weight_type=QuantType.QInt8)
    sess_q = ort.InferenceSession(str(path_q), providers=["CPUExecutionProvider"])
    y_q = sess_q.run(["y"], {"x": x.numpy()})[0]
    return {
        "fp32_onnx_vs_pytorch_max_abs": float(np.max(np.abs(y_fp - y_pt))),
        "int8_dynamic_vs_fp32_onnx_mse": float(np.mean((y_q - y_fp) ** 2)),
        "int8_dynamic_vs_fp32_onnx_max_abs": float(np.max(np.abs(y_q - y_fp))),
        "provider": sess_q.get_providers(),
        "weight_type": "QInt8",
        "mode": "dynamic",
    }


def main():
    _require_onnx()
    out = HERE / "results-32c-canary.json"
    g = np.random.default_rng(0)
    x = g.normal(0, 1, size=(16, 8)).astype(np.float32)
    # Plant one ugly value so a calm scale would clip, the way Chapter 32 taught.
    x[0, 0] = 12.0
    aff = from_minmax(float(x.min()), float(x.max()), qmin=-128, qmax=127, symmetric=True)
    qd = _qd_graph(HERE / "canary-qd.onnx", x, aff)
    mm = _dynamic_matmul_canary(HERE / "canary-linear-fp32.onnx", HERE / "canary-linear-dyn-int8.onnx")
    report = {
        "label": "toy",
        "seed": 0,
        "qd": qd,
        "dynamic_linear": mm,
        "note": "Canary only. Not Lab 32c's 135M complete-record row.",
    }
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    # A signedness bug would fail this; a last-bit convention should not.
    assert not qd["signedness_shift_bytes_suspect"], qd
    assert qd["onnx_y_max_abs_vs_affine"] < aff.scale + 1e-5, qd
    assert mm["fp32_onnx_vs_pytorch_max_abs"] < 1e-5, mm
    return report


if __name__ == "__main__":
    main()
