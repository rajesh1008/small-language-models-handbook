#!/usr/bin/env python3
"""Lab 44-B: a write into a shared last block must not change the sibling."""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cow_cache import CowPool, Seq, shared_stem

def main():
    pool = CowPool(n_blocks=16, block_size=16)
    a = shared_stem(pool, stem_tokens=32, stem_marker=1)
    b = Seq()
    b.share_from(a, pool)
    # Stem is two full blocks; both tables match; refcounts are 2.
    assert a.blocks == b.blocks
    assert a.tokens == 32 and b.tokens == 32
    assert all(pool.blocks[i].refcount == 2 for i in a.blocks)
    # Snapshot A's slots before B writes a new token (needs a new block, because 32 % 16 == 0).
    before = [list(pool.blocks[i].slots) for i in a.blocks]
    b.write(7, pool)
    after = [list(pool.blocks[i].slots) for i in a.blocks]
    assert before == after, "A's stem was mutated"
    assert b.blocks[:2] == a.blocks
    assert b.blocks[-1] not in a.blocks
    assert pool.blocks[a.blocks[0]].refcount == 2
    # Now a harder path: share a *partial* last block (24 tokens) and write into it.
    pool2 = CowPool(n_blocks=16, block_size=16)
    c = shared_stem(pool2, stem_tokens=24, stem_marker=3)
    d = Seq()
    d.share_from(c, pool2)
    assert c.blocks == d.blocks
    last = c.blocks[-1]
    assert pool2.blocks[last].refcount == 2
    d.write(9, pool2)
    assert c.blocks[-1] == last
    assert d.blocks[-1] != last, "CoW should have forked the partial last block"
    assert pool2.blocks[last].slots[7] == 3 and pool2.blocks[last].slots[8] == 0, "C's partial block must keep its stem and its empty tail"
    assert 9 not in pool2.blocks[last].slots
    assert pool2.blocks[d.blocks[-1]].slots[8] == 9
    assert pool2.blocks[last].refcount == 1
    out = {
        "passed": True,
        "full_stem_blocks": 2,
        "partial_forked": True,
        "label": "toy copy-on-write invariant, not a vLLM target timing",
    }
    Path(__file__).with_name("results-44b.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
