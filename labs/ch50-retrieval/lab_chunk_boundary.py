#!/usr/bin/env python3
"""Lab 50-A: a fault code can sit on a chunk boundary; overlap can keep it in one chunk."""
from __future__ import annotations

import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fieldnote.rag.chunk import char_chunks, holds

NEEDLE = "DOOR-12"
# 40 characters of prefix, then the needle, then a suffix. A size-40, overlap-0
# window places the cut in the middle of the needle (prefix is exactly 40).
# Size 40, prefix 37: the first window ends mid-needle ("DOO"), so overlap 0
# never holds the whole code. Overlap 8 starts the next window early enough to hold it.
PREFIX = "Inspect the landing door shoe.  Code "
assert len(PREFIX) == 37, len(PREFIX)
TEXT = PREFIX + NEEDLE + " is the published door-shoe fault code at Depot 14."


def main() -> dict:
    no_overlap = char_chunks(TEXT, size=40, overlap=0, doc_id="manual")
    with_overlap = char_chunks(TEXT, size=40, overlap=8, doc_id="manual")
    held0 = sum(holds(c, NEEDLE) for c in no_overlap)
    held8 = sum(holds(c, NEEDLE) for c in with_overlap)
    # The no-overlap target must split the needle; overlap 8 must keep it in at least one chunk.
    assert held0 == 0, [c.text for c in no_overlap]
    assert held8 >= 1, [c.text for c in with_overlap]
    row = {
        "passed": True,
        "text_len": len(TEXT),
        "needle": NEEDLE,
        "prefix_len": len(PREFIX),
        "size": 40,
        "chunks_overlap_0": len(no_overlap),
        "chunks_holding_needle_overlap_0": held0,
        "chunks_overlap_8": len(with_overlap),
        "chunks_holding_needle_overlap_8": held8,
        "split_example": [c.text for c in no_overlap if "DOOR" in c.text or "12" in c.text],
        "held_example": [c.text for c in with_overlap if holds(c, NEEDLE)],
        "label": "character-chunk fixture, not an embedding model",
    }
    Path(__file__).with_name("results-50a-chunk.json").write_text(json.dumps(row, indent=2) + "\n")
    print(json.dumps(row, indent=2))
    return row


if __name__ == "__main__":
    main()
