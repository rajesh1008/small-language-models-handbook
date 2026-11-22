import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from sparrow.quant.qat import StraightThroughSnap, fake_quant, affine_from_tensor, train_fake_quant_linear
from bitlinear import ternarise, BitLinear


def test_ste_has_gradient():
    w = torch.tensor([0.3, 1.1, -0.7], requires_grad=True)
    aff = affine_from_tensor(w, qmin=-4, qmax=3)
    y = fake_quant(w, aff).sum()
    y.backward()
    assert w.grad is not None
    assert torch.allclose(w.grad, torch.ones_like(w))


def test_qat_beats_ptq_on_plant():
    g = torch.Generator().manual_seed(0)
    w = torch.randn(8, 16, generator=g)
    x = torch.randn(64, 16, generator=g)
    _, report = train_fake_quant_linear(w, x, steps=300, lr=3e-4, warmup_steps=0, qmin=-4, qmax=3, seed=0)
    assert report.qat_mse < report.ptq_mse


def test_ternary_codes():
    g = torch.Generator().manual_seed(1)
    w = torch.randn(4, 32, generator=g)
    s, scale = ternarise(w)
    assert set(s.unique().tolist()).issubset({-1.0, 0.0, 1.0})
    assert scale.shape == (4, 1)
    layer = BitLinear(w)
    y = layer(torch.randn(3, 32, generator=g))
    assert y.shape == (3, 4)
    y.sum().backward()
    assert layer.weight.grad is not None


if __name__ == "__main__":
    test_ste_has_gradient()
    test_qat_beats_ptq_on_plant()
    test_ternary_codes()
    print("ok")
