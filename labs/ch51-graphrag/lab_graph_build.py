#!/usr/bin/env python3
"""Lab 51-A: build the fixture graph and run local search. No generate backend."""
from __future__ import annotations

import inspect, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fieldnote.graphrag import build as build_mod
from fieldnote.graphrag import search as search_mod
from fieldnote.graphrag.build import build_fixture
from fieldnote.graphrag.search import local_search, pack_nodes


def main() -> dict:
    src = inspect.getsource(build_mod) + inspect.getsource(search_mod)
    assert "v1/extract" not in src and "DoorClient" not in src
    g = build_fixture()
    n_nodes = len(g.nodes)
    n_edges = len(g.edges)
    kinds = {}
    for n in g.nodes.values():
        kinds[n.kind] = kinds.get(n.kind, 0) + 1

    # DOOR-12 should reach door-shoe in one hop, and the doors community.
    code = g.nodes["ent:door-12"]
    neigh1 = g.neighbours("ent:door-12", hops=1)
    assert "ent:door-shoe" in neigh1
    assert "comm:doors" in neigh1

    q = "What is the fault code for a worn door shoe?"
    hits = local_search(g, q, hops=1, k=5)
    ids = [h.node.id for h in hits]
    assert "ent:door-12" in ids
    packed = pack_nodes(hits, budget_tokens=80)
    assert "DOOR-12" in packed

    row = {
        "passed": True,
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "kinds": kinds,
        "door_12_hop1": sorted(neigh1),
        "door_shoe_query_ids": ids,
        "door_shoe_query_top": hits[0].node.id if hits else None,
        "packed_holds_DOOR_12": "DOOR-12" in packed,
        "store_has_no_door_client": True,
        "label": "fixture graph, explicit entities, not a 135M extract target",
    }
    Path(__file__).with_name("results-51a-graph.json").write_text(json.dumps(row, indent=2) + "\n")
    print(json.dumps({k: row[k] for k in ("passed","n_nodes","n_edges","kinds","door_shoe_query_ids","door_shoe_query_top","packed_holds_DOOR_12")}, indent=2))
    return row


if __name__ == "__main__":
    main()
