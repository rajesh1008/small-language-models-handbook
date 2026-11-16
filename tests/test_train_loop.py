import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sparrow.model.config import PRESETS, SparrowConfig, param_count  # noqa: E402
from sparrow.model.gpt import Sparrow  # noqa: E402
from sparrow.train.loop import TrainConfig, lr_at, token_loss, train  # noqa: E402
from sparrow.train.muon import newton_schulz  # noqa: E402

DATA = torch.randint(0, 64, (4000,), generator=torch.Generator().manual_seed(0))


def get_batch(n, g):
    ix = torch.randint(len(DATA) - 17, (n,), generator=g)
    return torch.stack([DATA[i:i + 16] for i in ix]), torch.stack([DATA[i + 1:i + 17] for i in ix])


def tiny():
    torch.manual_seed(0)
    return Sparrow(SparrowConfig(vocab_size=64, context_length=16, d_model=32, n_layers=2, n_heads=2))


@pytest.mark.parametrize("cfg", [SparrowConfig(), SparrowConfig(mlp="gelu", norm="layer", rope=False, tie_embeddings=False),
                                 SparrowConfig(mlp="moe"), SparrowConfig(n_kv_heads=2, qk_norm=True), PRESETS["sparrow-tiny"]])
def test_param_count_matches_model(cfg):
    assert param_count(cfg)["total"] == Sparrow(cfg).num_params()


def test_validate_catches_bad_shapes():
    with pytest.raises(ValueError, match="divisible"):
        SparrowConfig(d_model=100, n_heads=3).validate()
    with pytest.raises(ValueError, match="multiple"):
        SparrowConfig(n_heads=4, n_kv_heads=3).validate()


def test_resume_is_exact(tmp_path):
    c = TrainConfig(steps=12, micro_batch=4, warmup=3, log_every=1)
    straight = train(tiny(), get_batch, c)
    d = tmp_path / "ck"
    train(tiny(), get_batch, TrainConfig(**{**c.__dict__, "ckpt_dir": str(d), "ckpt_every": 3, "stop_at": 6}))
    resumed = train(tiny(), get_batch, TrainConfig(**{**c.__dict__, "ckpt_dir": str(d), "ckpt_every": 3}))
    assert [r["loss"] for r in resumed] == [r["loss"] for r in straight]


def test_token_weighted_loss_ignores_padding():
    logits = torch.randn(2, 4, 10)
    y = torch.tensor([[1, 2, -100, -100], [3, 4, 5, 6]])
    ce, n, _ = token_loss(logits, y)
    assert n.item() == 6
    ref = torch.nn.functional.cross_entropy(logits.view(-1, 10), y.view(-1), ignore_index=-100)
    assert torch.allclose(ce / n, ref)


def test_wsd_schedule_shape():
    c = TrainConfig(steps=100, warmup=10, schedule="wsd", decay_frac=0.2, lr=1.0, min_lr_frac=0.1)
    assert lr_at(50, c) == 1.0 and lr_at(79, c) == 1.0 and abs(lr_at(99, c) - 0.145) < 1e-9


def test_newton_schulz_is_near_orthogonal():
    G = torch.randn(32, 64)
    X = newton_schulz(G)
    s = torch.linalg.svdvals(X)
    assert s.min() > 0.5 and s.max() < 1.3


def test_hf_mapping_explicit_attention_width():
    from sparrow.model.config import from_hf, hf_param_count
    hf = dict(vocab_size=151936, hidden_size=1024, num_hidden_layers=28, num_attention_heads=16,
              num_key_value_heads=8, head_dim=128, intermediate_size=3072, tie_word_embeddings=True,
              max_position_embeddings=40960)
    assert hf_param_count(hf, qk_norm=True)["total"] == 596049920
    import pytest
    with pytest.raises(ValueError, match="cannot represent"):
        from_hf(hf)


def test_export_tied_roundtrip(tmp_path):
    from sparrow.train.export import export, load
    from sparrow.model.config import SparrowConfig
    from sparrow.model.gpt import Sparrow
    cfg = SparrowConfig(vocab_size=256, context_length=32, d_model=32, n_layers=1, n_heads=2)
    m = Sparrow(cfg).eval()
    p = tmp_path / "ck.pt"
    torch.save({"model": m.state_dict(), "config": cfg.to_dict(), "step": 12}, p)
    out = tmp_path / "model.safetensors"
    export(p, out)
    m2 = load(out).eval()
    x = torch.randint(0, 256, (2, 16))
    assert torch.equal(m(x)[0], m2(x)[0])
    assert m2.lm_head.weight is m2.tok_emb.weight
