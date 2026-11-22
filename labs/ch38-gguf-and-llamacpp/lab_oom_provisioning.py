#!/usr/bin/env python3
"""Teaching memory estimate for a 135M GGUF. Labelled estimate; no OOM probe unless PROBE=1
and the operator has confirmed the machine is free.
"""
import json, os, sys
from pathlib import Path

PARAMS = 134_515_008
F16_WEIGHT = PARAMS * 2
Q4_FLOOR = PARAMS // 2
CACHE_B_PER_TOK = 23_040  # 16-bit cache arithmetic from Chapter 34

def main():
    ctx = int(os.environ.get("CTX", "2048"))
    typ = os.environ.get("TYPE", "Q4_floor")
    weights = F16_WEIGHT if typ.upper().startswith("F16") else Q4_FLOOR
    cache = CACHE_B_PER_TOK * ctx
    out = {
        "label": "estimate, not a measured RSS, not a tok/s",
        "params": PARAMS,
        "type_assumption": typ,
        "weight_floor_bytes": weights,
        "cache_16bit_bytes_per_token": CACHE_B_PER_TOK,
        "context": ctx,
        "cache_bytes": cache,
        "weight_plus_cache_bytes": weights + cache,
        "buffer_term": "unknown, not included",
        "probe": "skipped unless PROBE=1 on a free machine; this script will not kill other jobs",
    }
    if os.environ.get("PROBE") == "1":
        out["probe"] = "refused: this teaching script does not probe OOM (no swap, shared box)"
    dest = Path(__file__).resolve().parent / "results-38-provision.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
