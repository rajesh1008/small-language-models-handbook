#!/usr/bin/env python3
"""Lab 51-C: a scripted local-then-global cascade on the cross-document question. No model."""
from __future__ import annotations

import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fieldnote.graphrag.build import build_fixture
from fieldnote.graphrag.search import global_search, local_search, pack_nodes

QUERY = "Where is the default door-furniture spare kept, and must an unfinished chiller leak test be filed?"
NEEDLES = ["Leeds", "not be filed as complete"]


def holds(text: str) -> bool:
    return all(n in text for n in NEEDLES)


def main() -> dict:
    g = build_fixture()
    loc = local_search(g, QUERY, hops=1, k=5)
    p1 = pack_nodes(loc, 80)
    steps = [{"step": 1, "dest": "local hops=1 budget=80", "holds": holds(p1),
              "ids": [h.node.id for h in loc]}]
    recovered = holds(p1)
    if not recovered:
        glob = global_search(g, QUERY, k=5)
        p2 = pack_nodes(glob, 80)
        steps.append({"step": 2, "dest": "global budget=80", "holds": holds(p2),
                      "ids": [h.node.id for h in glob]})
        recovered = holds(p2)
    assert steps[0]["holds"] is False
    assert recovered is True
    row = {"passed": True, "query": QUERY, "needles": NEEDLES, "steps": steps,
           "recovered": recovered,
           "label": "scripted cascade, no generate backend, no tool-calling model"}
    Path(__file__).with_name("results-51c-cascade.json").write_text(json.dumps(row, indent=2) + "\n")
    print(json.dumps(row, indent=2))
    return row


if __name__ == "__main__":
    main()
