import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from sparrow.quant.affine import Affine, from_minmax, error_report


def test_five_values():
    x = torch.tensor([-1.5, -0.2, 0.0, 0.4, 2.0])
    sym = from_minmax(float(x.min()), float(x.max()), symmetric=True)
    assert sym.zero == 0
    assert abs(sym.scale - (2.0 / 128)) < 1e-12
    q = sym.quantise(x)
    assert int(q[-1]) == 127
    xhat = sym.dequantise(q)
    assert abs(float(xhat[-1]) - 1.984375) < 1e-6
    assert float(xhat[2]) == 0.0

    asym = from_minmax(float(x.min()), float(x.max()), symmetric=False)
    assert asym.zero == -19
    assert abs(asym.scale - (3.5 / 255)) < 1e-12
    q2 = asym.quantise(x)
    x2 = asym.dequantise(q2)
    assert float(x2[2]) == 0.0
    assert abs(float(x2[-1]) - 3.5 / 255 * (127 - (-19))) < 1e-5


def test_clip_vs_round():
    x = torch.tensor([0.0, 0.1, 0.2, 5.0])
    aff = Affine(scale=0.01, zero=0, qmin=-128, qmax=127)
    r = error_report(x, aff)
    assert r["clip_frac"] > 0  # 5.0 / 0.01 = 500, clips
    assert r["unique_codes"] >= 3


def test_zero_point_roundtrip_zero():
    aff = from_minmax(-1.5, 2.0, symmetric=False)
    x = torch.tensor([0.0])
    assert float(aff.dequantise(aff.quantise(x))) == 0.0


if __name__ == "__main__":
    test_five_values()
    test_clip_vs_round()
    test_zero_point_roundtrip_zero()
    print("ok")
