import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from sparrow.quant.granularity import per_tensor, per_row, per_block, compare


def test_row_beats_tensor_on_lopsided_rows():
    # row 0 small, row 1 large
    x = torch.tensor([[0.01, -0.02, 0.015], [2.0, -1.5, 1.8]])
    t = per_tensor(x, symmetric=True)
    r = per_row(x, symmetric=True)
    assert r.n_scales == 2 and t.n_scales == 1
    assert r.report["mse"] < t.report["mse"]


def test_block_count():
    x = torch.arange(64, dtype=torch.float32).reshape(4, 16)
    b = per_block(x, block=32, symmetric=True)
    assert b.n_scales == 2


def test_compare_keys():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(8, 16, generator=g)
    d = compare(x, block=8)
    assert "per_tensor" in d and "per_row" in d and "block_8" in d


if __name__ == "__main__":
    test_row_beats_tensor_on_lopsided_rows()
    test_block_count()
    test_compare_keys()
    print("ok")
