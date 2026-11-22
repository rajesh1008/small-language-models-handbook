#!/usr/bin/env python3
"""Fast tests for the Chapter 44 toys. No model weights."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paged_cache import simulate, blocks_needed
from cow_cache import CowPool, Seq, shared_stem

def test_default_row():
    o = simulate([128, 64, 32, 16], 40, 16, 2048)
    assert o["used_tokens"] == 400
    assert o["paged_slots"] == 432
    assert o["contiguous_slots"] == 8192
    assert o["slot_ratio_paged_over_contig"] == 0.0527

def test_block_equals_max_len():
    o = simulate([128, 64, 32, 16], 40, 2048, 2048)
    assert o["paged_slots"] == o["contiguous_slots"] == 8192
    assert o["slot_ratio_paged_over_contig"] == 1.0

def test_blocks_needed():
    assert blocks_needed(0, 16) == 0
    assert blocks_needed(16, 16) == 1
    assert blocks_needed(17, 16) == 2

def test_cow_partial():
    pool = CowPool(16, 16)
    a = shared_stem(pool, 24, 3)
    b = Seq(); b.share_from(a, pool)
    last = a.blocks[-1]
    b.write(9, pool)
    assert a.blocks[-1] == last
    assert b.blocks[-1] != last
    assert pool.blocks[last].slots[8] == 0
    assert pool.blocks[b.blocks[-1]].slots[8] == 9

if __name__ == "__main__":
    for fn, f in list(globals().items()):
        if fn.startswith("test_") and callable(f):
            f()
            print("ok", fn)
    print("all ok")
