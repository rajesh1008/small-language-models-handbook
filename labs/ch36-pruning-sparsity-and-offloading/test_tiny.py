import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from prune import magnitude_unstructured, structured_rows, sparsify_2_4, bytes_estimate, embedding_params, vocab_trim_bytes, SMOLLM2_135M
from offload import OffloadPlan, decode_seconds, bytes_per_decoder_layer, transfer_seconds, ASSUMED_TIERS


def test_unstructured_keeps_k_and_zeros_the_rest():
    g = torch.Generator().manual_seed(0)
    w = torch.randn(8, 8, generator=g)
    kept, mask, rep = magnitude_unstructured(w, 0.25)
    assert rep.kept == 16
    assert int(mask.sum()) == 16
    assert torch.equal(kept[mask], w[mask])
    assert torch.all(kept[~mask] == 0)
    # The kept values are a prefix of the magnitude sort.
    assert kept.abs().sum() >= w.abs().flatten().kthvalue(w.numel() - 15).values * 16 - 1e-4


def test_structured_rows_zeros_whole_rows():
    w = torch.tensor([[10.0, 0.0], [0.0, 0.1], [0.0, 3.0]])
    kept, mask, rep = structured_rows(w, keep_rows=2)
    assert mask.tolist() == [True, False, True]
    assert kept[1].abs().sum() == 0
    assert rep.metadata_bits == 3
    assert rep.kept == 4


def test_2_4_keeps_two_per_group():
    # Unique magnitudes so the kept pair is unambiguous.
    w = torch.tensor([[0.1, 0.4, 0.2, 0.3, 1.0, 0.01, 0.5, 0.2]])
    kept, mask, rep = sparsify_2_4(w)
    assert mask[0, :4].tolist() == [False, True, False, True]
    assert mask[0, 4:].tolist() == [True, False, True, False]
    assert rep.density == 0.5
    assert rep.metadata_bits == 4 * 2
    assert kept[0, 0] == 0 and kept[0, 1] == 0.4


def test_2_4_rejects_bad_shape():
    try:
        sparsify_2_4(torch.zeros(3, 3))
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_embedding_arithmetic_matches_tied_135m():
    assert embedding_params(49152, 576, True) == 49152 * 576
    assert SMOLLM2_135M["params_full"] - SMOLLM2_135M["params_drop10_low"] == 35_400_960
    # Dropping 10 of 30 layers cannot remove the embedding table.
    saved = SMOLLM2_135M["params_full"] - SMOLLM2_135M["params_drop10_low"]
    emb = embedding_params(49152, 576, True)
    assert saved < SMOLLM2_135M["params_full"] * (10 / 30) + 1  # 26.3%, not 33%
    assert emb == 28_311_552
    trim = vocab_trim_bytes(8192)
    assert trim["params_saved"] == (49152 - 8192) * 576
    assert trim["bytes_saved"] == trim["params_saved"] * 2


def test_bytes_estimate_unstructured_has_mask_overhead():
    w = torch.ones(32, 32)
    _, _, rep = magnitude_unstructured(w, 0.5)
    est = bytes_estimate(rep, bits_per_value=16)
    # Half the values at 16-bit, plus 1 bit per weight, is more than half of dense 16-bit.
    assert est["sparse_bytes"] > est["dense_bytes"] // 2
    assert est["metadata_bytes"] == (32 * 32 + 7) // 8


def test_offload_plan_sum_and_simulator_label():
    b = bytes_per_decoder_layer()
    plan = OffloadPlan(n_layers=30, bytes_per_layer=b, layers_on_gpu=4, layers_on_cpu=10, layers_on_disk=16)
    out = decode_seconds(plan, n_tokens=128, compute_seconds_per_layer=0.002, overlap=True)
    assert out["label"] == "teaching-simulator"
    assert out["n_tokens"] == 128
    assert out["seconds_to_stage_one_disk_layer"] == transfer_seconds(b, ASSUMED_TIERS["disk"]) + transfer_seconds(b, ASSUMED_TIERS["cpu"])
    # GPU-only should be faster than a disk-heavy plan at the same compute.
    gpu = OffloadPlan(n_layers=30, bytes_per_layer=b, layers_on_gpu=30, layers_on_cpu=0, layers_on_disk=0)
    fast = decode_seconds(gpu, n_tokens=128, compute_seconds_per_layer=0.002, overlap=True)
    assert fast["seconds_total"] < out["seconds_total"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("all ok")
