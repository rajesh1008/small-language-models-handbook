#!/usr/bin/env python3
"""Lab 49-A: governed memory is superseded, not silently edited, and retrieve skips inactive items."""
from __future__ import annotations
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fieldnote.memory.store import MemoryStore


def main() -> dict:
    store = MemoryStore()
    first = store.write("Default depot is Leeds.", kind="long_term", item_id="m1")
    assert first.active and first.superseded_by is None
    second = store.supersede("m1", "Default depot is Manchester.")
    assert first.superseded_by == second.id
    assert not first.active and second.active
    assert store.get("m1").text == "Default depot is Leeds."  # the old text remains
    hits = store.retrieve("depot Leeds")
    assert [h.id for h in hits] == [] or "m1" not in [h.id for h in hits]
    # keyword "Leeds" should not surface the superseded item by default
    assert all(h.id != "m1" for h in store.retrieve("Leeds"))
    old_hits = store.retrieve("Leeds", include_inactive=True)
    assert any(h.id == "m1" for h in old_hits)
    man = store.retrieve("Manchester depot")
    assert man and man[0].id == second.id
    row = {
        "passed": True,
        "old_text_kept": store.get("m1").text,
        "active_text": second.text,
        "superseded_by": first.superseded_by,
        "retrieve_skips_superseded": all(h.id != "m1" for h in store.retrieve("Leeds")),
        "label": "in-memory store fixture, not a 135M target",
    }
    Path(__file__).with_name("results-49a.json").write_text(json.dumps(row, indent=2) + "\n")
    print(json.dumps(row, indent=2))
    return row


if __name__ == "__main__":
    main()
