import json
from pathlib import Path
import torch

LAB_DIR = Path(__file__).resolve().parent


def test_lab42a_summary_invariants():
    d = json.loads((LAB_DIR / "lab42a_summary.json").read_text())
    assert d["n_assertions_passed"] == 7
    assert all(d["assertions"].values())
    assert d["fusion_and_attention"]["rmsnorm"]["speedup_x"] > 2.0
    assert d["fusion_and_attention"]["attention"][-1]["speedup_x"] > 10.0


def test_roofline_arithmetic_intensity_formula():
    K = N = 2048
    ai_1 = (1 * K * N) / (1 * K + K * N + 1 * N)
    ai_512 = (512 * K * N) / (512 * K + K * N + 512 * N)
    assert abs(ai_1 - 1.0) < 0.01
    assert abs(ai_512 - 341.33) < 0.05


def test_online_flash_softmax_exactness():
    import sys
    sys.path.insert(0, str(LAB_DIR))
    from reader_run_cuda_triton_kernels import online_flash_softmax_reference
    torch.manual_seed(0)
    q, k, v = torch.randn(64, 32), torch.randn(64, 32), torch.randn(64, 32)
    out_on = online_flash_softmax_reference(q, k, v, block_n=16)
    out_ref = torch.softmax((q @ k.T) * (32 ** -0.5), dim=-1) @ v
    assert float((out_on - out_ref).abs().max()) < 1e-5
