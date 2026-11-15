"""Chapter 7: decode speed bounds from memory bandwidth, and the roofline ridge point.

Hardware numbers are approximate public figures (Nov 2026); replace with your own.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sparrow.calc.resources import arithmetic_intensity, decode_tokens_per_second_bound, ridge_point  # noqa: E402

HW = [  # name, bandwidth GB/s, peak dense bf16/fp16 TFLOPS
    ("laptop DDR5 CPU", 90, 2),
    ("Apple M-series Pro", 270, 15),
    ("RTX 4090-class GPU", 1000, 165),
    ("H100-class GPU", 3350, 990),
]
n_params = 4.0e9
print(f"{'hardware':22}{'bf16 tok/s':>11}{'q4 tok/s':>10}{'ridge FLOP/B':>14}")
for name, bw, tf in HW:
    print(f"{name:22}{decode_tokens_per_second_bound(n_params, 'bf16', bw):11.1f}"
          f"{decode_tokens_per_second_bound(n_params, 'q4', bw):10.1f}{ridge_point(tf, bw):14.0f}")
print("\narithmetic intensity of decode (bf16) by batch size:")
for b in [1, 8, 64, 256]:
    print(f"  batch {b:4d}: {arithmetic_intensity(b, 'bf16'):6.0f} FLOP/byte")
