import pickle
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_onnx import UntrustedPickle, refuse_pickle, list_ops, coverage_gap

HERE = Path(__file__).resolve().parent
CH32 = HERE.parent / "ch32-ptq-and-calibration"


def test_refuse_pickle(tmp_path=HERE):
    p = HERE / "_tmp.pkl"
    p.write_bytes(pickle.dumps({"a": 1}))
    try:
        try:
            refuse_pickle(p)
        except UntrustedPickle:
            return
        raise AssertionError("expected UntrustedPickle")
    finally:
        p.unlink(missing_ok=True)


def test_canary_qd_ops():
    path = CH32 / "canary-qd.onnx"
    if not path.exists():
        return  # canary not generated on this checkout; skip
    info = list_ops(path)
    assert "QuantizeLinear" in info["ops"]
    assert "DequantizeLinear" in info["ops"]
    gap = coverage_gap(path, {"Gemm", "MatMul"})
    assert "QuantizeLinear" in gap["missing_ops"]


def test_canary_linear_listed():
    path = CH32 / "canary-linear-fp32.onnx"
    if not path.exists():
        return
    info = list_ops(path)
    assert info["n_nodes"] >= 1
    assert info["bytes"] > 0


if __name__ == "__main__":
    test_refuse_pickle()
    print("ok test_refuse_pickle")
    test_canary_qd_ops()
    print("ok test_canary_qd_ops")
    test_canary_linear_listed()
    print("ok test_canary_linear_listed")
    print("all ok")
