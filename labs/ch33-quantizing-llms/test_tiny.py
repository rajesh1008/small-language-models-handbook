import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch

from sparrow.quant.gptq import (
    apply_awq_scales,
    awq_channel_scales,
    gptq_weight,
    hadamard,
    hqq_fit,
    rotate_weight_and_acts,
    rtn_weight,
)


def test_hadamard_orthogonal():
    h = hadamard(8)
    eye = h.T @ h
    assert torch.allclose(eye, torch.eye(8), atol=1e-5)


def test_rotation_preserves_product():
    g = torch.Generator().manual_seed(0)
    w = torch.randn(6, 8, generator=g)
    x = torch.randn(16, 8, generator=g)
    w2, x2, _ = rotate_weight_and_acts(w, x)
    assert torch.allclose(x @ w.T, x2 @ w2.T, atol=1e-5)


def test_awq_preserves_product():
    g = torch.Generator().manual_seed(1)
    w = torch.randn(6, 8, generator=g)
    x = torch.randn(16, 8, generator=g)
    s = awq_channel_scales(x, w, alpha=0.5)
    w2, x2 = apply_awq_scales(w, x, s)
    assert torch.allclose(x @ w.T, x2 @ w2.T, atol=1e-5)


def test_gptq_beats_rtn_on_planted_layer():
    """A few loud input channels plus a correlated quieter set: RTN spends grid badly,
    GPTQ can move error into later columns that the Hessian says can help."""
    g = torch.Generator().manual_seed(0)
    n, inn, out = 64, 16, 8
    x = torch.randn(n, inn, generator=g) * 0.3
    # plant two loud, rarely seen spikes on columns 0 and 1
    x[:4, 0] = 4.0
    x[:4, 1] = -3.5
    w = torch.randn(out, inn, generator=g) * 0.5
    w[:, 0] *= 6.0
    w[:, 1] *= 6.0
    # columns 2.. are a cheap compensation bank
    res = gptq_weight(w, x, group_size=16, qmin=-8, qmax=7, symmetric=True, damp=0.01)
    assert res.output_mse_cal < res.rtn_output_mse_cal
    assert res.output_mse_cal < 0.99 * res.rtn_output_mse_cal


def test_hqq_runs_and_is_finite():
    g = torch.Generator().manual_seed(2)
    w = torch.randn(4, 16, generator=g)
    wq, s, z = hqq_fit(w, group_size=8, symmetric=False, iters=4)
    assert torch.isfinite(wq).all()
    assert s.shape == (4, 2)


if __name__ == "__main__":
    test_hadamard_orthogonal()
    test_rotation_preserves_product()
    test_awq_preserves_product()
    test_gptq_beats_rtn_on_planted_layer()
    test_hqq_runs_and_is_finite()
    print("ok")
