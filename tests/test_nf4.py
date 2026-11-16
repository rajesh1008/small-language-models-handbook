import math

import pytest
import torch
import torch.nn as nn

from sparrow.adapt.lora import LoRALinear
from sparrow.adapt.nf4 import NF4, INT8, NF4Linear, NF4Weight, normal_map, quantise_blocks, dequantise_blocks


def test_table_matches_normal_quantiles():
    assert torch.allclose(normal_map(), NF4, atol=1e-6)
    assert NF4[7] == 0.0 and NF4.min() == -1 and NF4.max() == 1


def test_roundtrip_error_beats_uniform_int4_on_gaussian():
    torch.manual_seed(0)
    w = torch.randn(64 * 256)
    nf = dequantise_blocks(*quantise_blocks(w, NF4, 64), NF4, 64)
    uni = torch.linspace(-1, 1, 16)
    un = dequantise_blocks(*quantise_blocks(w, uni, 64), uni, 64)
    assert ((w - nf) ** 2).mean() < ((w - un) ** 2).mean()


def test_packing_and_shape():
    torch.manual_seed(0)
    w = torch.randn(48, 40)
    q = NF4Weight(w)
    d = q.dequantise()
    assert d.shape == w.shape
    rel = (d - w).norm() / w.norm()
    assert rel < 0.15


def test_double_quant_saves_bits():
    torch.manual_seed(0)
    w = torch.randn(256, 256)          # 65,536 weights: exactly 4 second-level blocks
    single, double = NF4Weight(w, double=False), NF4Weight(w, double=True)
    assert math.isclose(single.bits_per_weight(), 4 + 32 / 64, rel_tol=1e-9)
    assert double.bits_per_weight() < 4.2
    assert (double.dequantise() - single.dequantise()).abs().max() < 0.05


def test_lora_on_nf4_base_trains_only_adapter():
    torch.manual_seed(0)
    base = nn.Linear(32, 16)
    q = NF4Linear(base)
    layer = LoRALinear(q, r=4, alpha=8)
    x = torch.randn(5, 32)
    assert torch.allclose(layer(x), q(x), atol=1e-6)
    layer(x).sum().backward()
    names = [n for n, p in layer.named_parameters() if p.requires_grad]
    assert sorted(names) == ["A", "B"]
    assert layer.B.grad.abs().sum() > 0


def test_merge_and_pissa_refuse_quantised_base():
    q = NF4Linear(nn.Linear(16, 8))
    layer = LoRALinear(q, r=2)
    with pytest.raises(TypeError):
        layer.merge()
    with pytest.raises(TypeError):
        LoRALinear(NF4Linear(nn.Linear(16, 8)), r=2, variant="pissa")


def test_apply_lora_finds_quantised_layers():
    from sparrow.adapt.lora import apply_lora
    from sparrow.adapt.nf4 import quantise_model
    m = nn.Sequential()
    m.add_module("q_proj", nn.Linear(16, 16))
    assert quantise_model(m, ("q_proj",)) == 1
    assert apply_lora(m, targets=("q_proj",), r=2) == ["q_proj"]
