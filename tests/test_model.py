import math

import torch

from sparrow.model.attention import attention_weights
from sparrow.model.config import SparrowConfig
from sparrow.model.gpt import Sparrow
from sparrow.model.moe import TopKMoE


def tiny(**kw):
    base = dict(vocab_size=64, context_length=16, d_model=32, n_layers=2, n_heads=4)
    base.update(kw)
    return Sparrow(SparrowConfig(**base))


def test_attention_rows_sum_to_one_and_are_causal():
    q, k = torch.randn(1, 2, 5, 8), torch.randn(1, 2, 5, 8)
    w = attention_weights(q, k)
    assert torch.allclose(w.sum(-1), torch.ones(1, 2, 5))
    assert torch.all(w.triu(diagonal=1) == 0)


def test_forward_shapes_and_initial_loss():
    torch.manual_seed(0)
    m = tiny()
    x = torch.randint(0, 64, (3, 16))
    targets = torch.randint(0, 64, (3, 16))  # not x: tied embeddings favour copying at init
    logits, loss = m(x, targets)
    assert logits.shape == (3, 16, 64)
    assert abs(loss.item() - math.log(64)) < 0.5  # near the uniform guess


def test_no_peeking_at_the_future():
    torch.manual_seed(0)
    m = tiny().eval()
    x = torch.randint(0, 64, (1, 16))
    y = x.clone()
    y[0, -1] = (y[0, -1] + 1) % 64
    a, _ = m(x)
    b, _ = m(y)
    assert torch.allclose(a[0, :-1], b[0, :-1], atol=1e-6)


def test_gqa_and_variants_run():
    for kw in [dict(n_kv_heads=1), dict(n_kv_heads=2), dict(norm="layer", mlp="gelu", rope=False)]:
        m = tiny(**kw)
        assert m(torch.randint(0, 64, (2, 8)))[0].shape == (2, 8, 64)


def test_generate_extends_sequence():
    torch.manual_seed(0)
    out = tiny().generate(torch.zeros(1, 3, dtype=torch.long), 20, temperature=0.8, top_k=5)
    assert out.shape == (1, 23)


def test_moe_shapes_and_active_params():
    moe = TopKMoE(16, 32, n_experts=4, k=2)
    y = moe(torch.randn(2, 5, 16))
    assert y.shape == (2, 5, 16)
    assert moe.last_load.sum().item() == 2 * 5 * 2
    assert moe.active_params() < sum(p.numel() for p in moe.parameters())


def test_rope_scores_depend_only_on_offset():
    from sparrow.model.attention import apply_rope, rope_tables
    torch.manual_seed(1)
    cos, sin = rope_tables(8, 64)
    q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)

    def score(m, n):
        qm = apply_rope(q.expand(1, 1, m + 1, 8), cos, sin)[..., m, :]
        kn = apply_rope(k.expand(1, 1, n + 1, 8), cos, sin)[..., n, :]
        return (qm * kn).sum().item()

    assert abs(score(5, 2) - score(40, 37)) < 1e-4
    assert abs(score(5, 2) - score(5, 4)) > 1e-3


def test_moe_balance_loss_bounds():
    from sparrow.model.moe import TopKMoE
    torch.manual_seed(0)
    moe = TopKMoE(16, 32, n_experts=4, k=1)
    moe(torch.randn(2, 64, 16))
    assert 1.0 <= moe.aux_loss.item() < 4.0
    with torch.no_grad():
        moe.router.weight.zero_()
        moe.router.weight[0] += 10.0
    moe(torch.ones(2, 64, 16))
    assert moe.aux_loss.item() > 3.9      # collapsed onto one expert


def test_attention_weights_are_causal_rows():
    """Chapter 4: rows sum to one, nothing above the diagonal, the diagonal itself non-zero."""
    import torch
    from sparrow.model.attention import attention_weights
    torch.manual_seed(0)
    q, k = torch.randn(1, 2, 8, 16), torch.randn(1, 2, 8, 16)
    w = attention_weights(q, k)
    assert torch.allclose(w.sum(-1), torch.ones(1, 2, 8))
    assert torch.all(w.triu(diagonal=1) == 0)
    assert torch.all(w.diagonal(dim1=-2, dim2=-1) > 0)
