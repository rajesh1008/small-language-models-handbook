from sparrow.calc.resources import (ModelShape, arithmetic_intensity, count_params, decode_tokens_per_second_bound,
                                    gib, kv_cache_bytes, training_flops)
from sparrow.model.gqa import kv_bytes_per_token, mla_bytes_per_token


def test_param_count_matches_hand_arithmetic():
    m = ModelShape("toy", vocab=100, d_model=8, n_layers=1, n_heads=2, n_kv_heads=2, ffn_hidden=16)
    p = count_params(m)
    assert p["embedding"] == 800
    assert p["attention_per_layer"] == 4 * 8 * 8
    assert p["mlp_per_layer"] == 3 * 8 * 16
    assert p["total"] == 800 + 256 + 384 + 16 + 8


def test_kv_cache_and_bounds():
    m = ModelShape("x", 1000, 4096, 32, 32, 8, 14336)
    assert kv_cache_bytes(m, 1) == 2 * 32 * 8 * 128 * 2
    assert abs(gib(kv_cache_bytes(m, 32768)) - 4.0) < 1e-9
    assert decode_tokens_per_second_bound(4e9, "bf16", 100) == 12.5
    assert arithmetic_intensity(8, "bf16") == 8
    assert training_flops(1e9, 20e9) == 1.2e20


def test_gqa_mla_helpers():
    assert kv_bytes_per_token(4, 8, 32) == 4096
    assert kv_bytes_per_token(4, 2, 32) == 1024
    assert mla_bytes_per_token(4, 64, 16) == 640
