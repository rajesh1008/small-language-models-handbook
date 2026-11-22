import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from sparrow.quant.calibrate import absmax_range, percentile_range, mse_search_range, smooth_channels, report_on
from sparrow.quant.affine import from_minmax, error_report


def test_absmax_matches_from_minmax():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(64, generator=g)
    rng = absmax_range(x, symmetric=True)
    aff = rng.affine(symmetric=True)
    aff2 = from_minmax(float(x.min()), float(x.max()), symmetric=True)
    assert abs(aff.scale - aff2.scale) < 1e-12
    assert aff.zero == 0


def test_percentile_clips_tail():
    x = torch.arange(1000, dtype=torch.float32)  # 0..999, one added tail
    x[-1] = 1.0e6
    a = report_on(x, absmax_range(x, symmetric=True), symmetric=True)
    p = report_on(x, percentile_range(x, 99.0, symmetric=True), symmetric=True)
    assert p["clip_frac"] > a["clip_frac"]
    assert p["unique_codes"] > a["unique_codes"]


def test_smoothquant_product_unchanged():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(8, 16, generator=g)
    w = torch.randn(4, 16, generator=g) * 0.05
    x2, w2, s = smooth_channels(x, w, alpha=0.5)
    y = x @ w.T
    y2 = x2 @ w2.T
    assert torch.allclose(y, y2, rtol=1e-5, atol=1e-5)
    assert s.shape == (16,)


def test_mse_search_returns_row():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(256, generator=g)
    rng, rows = mse_search_range(x, candidates=[99.0, 100.0], symmetric=True)
    assert len(rows) == 2
    assert rng.rule in {r["rule"] for r in rows}


if __name__ == "__main__":
    test_absmax_matches_from_minmax()
    test_percentile_clips_tail()
    test_smoothquant_product_unchanged()
    test_mse_search_returns_row()
    print("ok")
