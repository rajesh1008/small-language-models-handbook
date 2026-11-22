"""Toy Table 36.1: planted 16x32 weight, seed 0. Label every number a toy.

Also writes exact 135M arithmetic (embedding trim, layer-drop byte fractions)
from SMOLLM2_135M, which is config arithmetic plus the Chapter 21 measured
parameter counts, not a new 135M quality run.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from prune import (
    SMOLLM2_135M,
    bytes_estimate,
    magnitude_unstructured,
    sparsify_2_4,
    structured_rows,
    vocab_trim_bytes,
)
from offload import OffloadPlan, bytes_per_decoder_layer, decode_seconds

HERE = Path(__file__).resolve().parent


def main():
    g = torch.Generator().manual_seed(0)
    w = torch.randn(16, 32, generator=g)
    # Plant a few large entries so magnitude and 2:4 disagree on which values matter.
    w[0, 0] = 6.0
    w[0, 1] = 5.5
    w[0, 2] = 5.25
    w[0, 3] = 0.01
    w[7, 8:12] = torch.tensor([0.02, 4.0, 3.5, 0.03])

    rows = []
    kept_u, _, ru = magnitude_unstructured(w, 0.5)
    rows.append({"method": ru.method, "density": ru.density, "mse": ru.mse, **bytes_estimate(ru),
                 "metadata_bits": ru.metadata_bits, "kept": ru.kept})
    kept_s, _, rs = structured_rows(w, keep_rows=8)
    rows.append({"method": rs.method, "density": rs.density, "mse": rs.mse, **bytes_estimate(rs),
                 "metadata_bits": rs.metadata_bits, "kept": rs.kept})
    kept_24, _, r24 = sparsify_2_4(w)
    rows.append({"method": r24.method, "density": r24.density, "mse": r24.mse, **bytes_estimate(r24),
                 "metadata_bits": r24.metadata_bits, "kept": r24.kept})

    arith = {
        "params_full": SMOLLM2_135M["params_full"],
        "params_drop10_low": SMOLLM2_135M["params_drop10_low"],
        "params_saved_drop10": SMOLLM2_135M["params_full"] - SMOLLM2_135M["params_drop10_low"],
        "fraction_saved_drop10": (SMOLLM2_135M["params_full"] - SMOLLM2_135M["params_drop10_low"]) / SMOLLM2_135M["params_full"],
        "would_be_if_linear_in_layers": 10 / 30,
        "embedding_params_tied": 49152 * 576,
        "vocab_trim_8192": vocab_trim_bytes(8192),
        "vocab_trim_16384": vocab_trim_bytes(16384),
        "bytes_per_decoder_layer_16bit_approx": bytes_per_decoder_layer(),
    }
    b = bytes_per_decoder_layer()
    sim = decode_seconds(
        OffloadPlan(n_layers=30, bytes_per_layer=b, layers_on_gpu=4, layers_on_cpu=10, layers_on_disk=16),
        n_tokens=128,
        compute_seconds_per_layer=0.002,
        overlap=True,
    )
    report = {
        "label": "toy",
        "seed": 0,
        "shape": [16, 32],
        "rows": rows,
        "arithmetic_135m": arith,
        "offload_simulator": {k: sim[k] for k in sim if k != "assumed_bandwidths_Bps"},
        "offload_assumed_bandwidths_Bps": sim["assumed_bandwidths_Bps"],
        "note": "Toy MSE and a labelled simulator. Not a 135M complete-record rate or a measured decode speed.",
    }
    dest = HERE / "results-36a-toy.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
