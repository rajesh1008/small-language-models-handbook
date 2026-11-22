#!/usr/bin/env python3
"""Lab 44-A: the toy block allocator wastes far fewer slots than a max-len reservation."""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paged_cache import simulate, blocks_needed

def main():
    out = simulate([128, 64, 32, 16], n_decode=40, block_size=16, max_len=2048)
    # After 40 decode tokens, lengths are 168, 104, 72, 56; blocks 11, 7, 5, 4.
    assert out["used_tokens"] == 168 + 104 + 72 + 56
    assert out["paged_slots"] == (11 + 7 + 5 + 4) * 16
    assert out["contiguous_slots"] == 4 * 2048
    assert out["paged_slots"] < out["contiguous_slots"]
    assert out["waste_paged_slots"] < out["waste_contiguous_slots"]
    # Internal fragmentation at most block_size-1 per sequence
    assert out["waste_paged_slots"] <= 4 * 15
    Path(__file__).with_name("results-44a.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"passed": True, **{k: out[k] for k in
        ("used_tokens", "paged_slots", "contiguous_slots", "waste_paged_slots",
         "waste_contiguous_slots", "slot_ratio_paged_over_contig", "label")}}, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
