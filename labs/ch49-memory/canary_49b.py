#!/usr/bin/env python3
"""Lab 49-B: compaction keeps sources, packing respects a token budget, and the store does not file."""
from __future__ import annotations
import json, inspect, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fieldnote.memory import store as store_mod
from fieldnote.memory.store import MemoryStore, whitespace_tokens


def main() -> dict:
    src = inspect.getsource(store_mod)
    assert "v1/extract" not in src and "handle_extract" not in src and "DoorClient" not in src

    s = MemoryStore()
    a = s.write("Ticket one, Leeds lift, door shoe, twelve minutes.", item_id="a")
    b = s.write("Ticket two, Manchester chiller, low gas, forty minutes.", item_id="b")
    c = s.write("Ticket three, Leeds lift, door shoe again, ten minutes.", item_id="c")
    summary = "Two Leeds door-shoe tickets and one Manchester chiller ticket."
    compact = s.compact(["a", "b", "c"], summary)
    assert compact.kind == "compact" and compact.source_ids == ["a", "b", "c"]
    assert not a.active and not b.active and not c.active and compact.active
    assert s.get("a").text.startswith("Ticket one")  # sources were not deleted
    assert s.get("a").compacted_into == compact.id

    # pack under a small budget: only the compact item is active
    packed = s.pack(budget_tokens=20)
    assert packed == [compact]
    assert s.pack_tokens(packed) == len(whitespace_tokens(summary))

    # a fresh store packs in time order and stops before exceeding the budget
    t = MemoryStore()
    t.write("one two three")
    t.write("four five")
    t.write("six seven eight nine")
    # 3+2=5, not over, so first and second; the third item (4 tokens) would be 9.
    packed2 = t.pack(budget_tokens=5)
    assert [i.text for i in packed2] == ["one two three", "four five"]
    assert t.pack_tokens(packed2) == 5
    packed3 = t.pack(budget_tokens=4)
    assert [i.text for i in packed3] == ["one two three"]

    row = {
        "passed": True,
        "source_ids": compact.source_ids,
        "sources_kept": True,
        "store_has_no_door_client": True,
        "pack_tokens_at_budget_5": 5,
        "pack_tokens_at_budget_4": t.pack_tokens(packed3),
        "label": "in-memory store fixture, not a 135M target",
    }
    Path(__file__).with_name("results-49b.json").write_text(json.dumps(row, indent=2) + "\n")
    print(json.dumps(row, indent=2))
    return row


if __name__ == "__main__":
    main()
