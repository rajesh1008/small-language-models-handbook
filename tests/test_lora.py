"""Tiny tests for sparrow.adapt.lora: identity at initialisation, merge equivalence, gradient flow, counts."""
import torch
import torch.nn as nn

from sparrow.adapt.lora import LoRALinear, apply_lora, merge_all, trainable

torch.set_num_threads(1)


def _lin(seed=0, i=12, o=10):
    torch.manual_seed(seed)
    return nn.Linear(i, o)


def test_identity_at_init_all_variants():
    x = torch.randn(4, 12)
    for v in ("lora", "dora", "pissa"):
        base = _lin()
        ref = base(x).detach().clone()
        layer = LoRALinear(base, r=4, alpha=8, variant=v)
        assert torch.allclose(layer(x), ref, atol=1e-5), v


def test_parameter_count():
    layer = LoRALinear(_lin(), r=4)
    n = sum(p.numel() for p in layer.parameters() if p.requires_grad)
    assert n == 4 * (12 + 10)
    dora = LoRALinear(_lin(), r=4, variant="dora")
    assert sum(p.numel() for p in dora.parameters() if p.requires_grad) == 4 * (12 + 10) + 10


def test_only_adapter_gets_gradients():
    layer = LoRALinear(_lin(), r=2)
    layer(torch.randn(3, 12)).sum().backward()
    assert layer.base.weight.grad is None
    assert layer.A.grad is not None and layer.B.grad is not None
    assert torch.count_nonzero(layer.A.grad) == 0        # B = 0, so A's first gradient is zero
    assert torch.count_nonzero(layer.B.grad) > 0


def test_merge_matches_unmerged():
    x = torch.randn(5, 12)
    for v in ("lora", "dora"):
        layer = LoRALinear(_lin(), r=3, variant=v)
        with torch.no_grad():
            layer.B.normal_()
        y = layer(x).detach().clone()
        layer.merge()
        assert torch.allclose(layer(x), y, atol=1e-5), v


def test_rank_of_update_is_at_most_r():
    layer = LoRALinear(_lin(i=20, o=20), r=3)
    with torch.no_grad():
        layer.B.normal_()
    assert torch.linalg.matrix_rank(layer.delta()) <= 3


def test_rslora_scale():
    assert LoRALinear(_lin(), r=16, alpha=16, rslora=True).scale == 4.0
    assert LoRALinear(_lin(), r=16, alpha=16).scale == 1.0


def test_apply_and_merge_on_a_block():
    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj, self.k_proj, self.v_proj = nn.Linear(8, 8), nn.Linear(8, 8), nn.Linear(8, 8)

        def forward(self, x):
            return self.q_proj(x) + self.k_proj(x) + self.v_proj(x)

    torch.manual_seed(0)
    m = nn.Sequential(Attn(), Attn())
    names = apply_lora(m, targets=("q_proj", "v_proj"), r=2)
    assert len(names) == 4
    t, total = trainable(m)
    assert t == 4 * 2 * (8 + 8)
    x = torch.randn(2, 8)
    for mod in m.modules():
        if isinstance(mod, LoRALinear):
            with torch.no_grad():
                mod.B.normal_()
    y = m(x).detach().clone()
    assert merge_all(m) == 4
    assert torch.allclose(m(x), y, atol=1e-5)


def test_sparrow_target_names_differ_from_llama():
    """Sparrow's MLP layers are gate/up/down, not *_proj: Llama-style names silently miss them."""
    from sparrow.model.config import SparrowConfig
    from sparrow.model.gpt import Sparrow
    torch.manual_seed(0)
    cfg = SparrowConfig(n_layers=2)
    llama_names = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    sparrow_names = ("q_proj", "k_proj", "v_proj", "o_proj", "gate", "up", "down")
    assert len(apply_lora(Sparrow(cfg), targets=llama_names, r=2)) == 4 * 2
    m = Sparrow(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 16))
    ref = m(idx)
    ref = (ref[0] if isinstance(ref, tuple) else ref).detach()
    assert len(apply_lora(m, targets=sparrow_names, r=2)) == 7 * 2
    out = m(idx)
    out = out[0] if isinstance(out, tuple) else out
    assert torch.allclose(out, ref, atol=1e-5)
