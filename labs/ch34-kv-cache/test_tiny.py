import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import torch
from kv_quant import (
    SMOLLM2_135M,
    attention_output,
    bytes_per_token,
    cache_bytes,
    kivi_style,
    quantise_along,
    reconstruction_report,
    smollm2_cache_bytes,
)


def test_smollm2_bf16_bytes_per_token():
    # 2 * 30 * 3 * 64 * 2 = 23040
    assert bytes_per_token(30, 3, 64, 16) == 23040
    assert smollm2_cache_bytes(8192, 16) == 23040 * 8192
    assert smollm2_cache_bytes(8192, 8) == 11520 * 8192
    assert smollm2_cache_bytes(8192, 4) == ((2 * 30 * 3 * 64 * 4 + 7) // 8) * 8192
    assert SMOLLM2_135M["head_dim"] * SMOLLM2_135M["n_heads"] == SMOLLM2_135M["hidden_size"]


def test_per_channel_beats_per_tensor_on_loud_channel():
    g = torch.Generator().manual_seed(0)
    k = torch.randn(2, 16, 8, generator=g) * 0.3
    k[:, :, 0] *= 8  # loud channel
    tens, _ = quantise_along(k.reshape(1, -1, k.numel() // 1)[:], axis=2) if False else (None, None)
    # per-tensor: flatten, one scale
    from sparrow.quant.affine import from_minmax
    aff = from_minmax(float(k.min()), float(k.max()), qmin=-8, qmax=7, symmetric=True)
    kt = aff.dequantise(aff.quantise(k))
    kc, _ = quantise_along(k, axis=2, qmin=-8, qmax=7, symmetric=True)
    mse_t = float(((k - kt) ** 2).mean())
    mse_c = float(((k - kc) ** 2).mean())
    assert mse_c < mse_t


def test_kivi_residual_keeps_tail_exact():
    g = torch.Generator().manual_seed(1)
    k = torch.randn(2, 20, 8, generator=g)
    v = torch.randn(2, 20, 8, generator=g)
    kq, vq = kivi_style(k, v, bits=4, residual_tokens=4)
    assert torch.equal(kq[:, -4:, :], k[:, -4:, :].float())
    assert torch.equal(vq[:, -4:, :], v[:, -4:, :].float())
    assert not torch.equal(kq[:, :16, :], k[:, :16, :].float())


def test_attention_output_shape():
    g = torch.Generator().manual_seed(2)
    q = torch.randn(2, 3, 8, generator=g)
    k = torch.randn(2, 10, 8, generator=g)
    v = torch.randn(2, 10, 8, generator=g)
    y = attention_output(q, k, v)
    assert y.shape == (2, 3, 8)


if __name__ == "__main__":
    test_smollm2_bf16_bytes_per_token()
    test_per_channel_beats_per_tensor_on_loud_channel()
    test_kivi_residual_keeps_tail_exact()
    test_attention_output_shape()
    print("ok")
