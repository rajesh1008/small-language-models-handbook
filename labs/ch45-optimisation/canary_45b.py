#!/usr/bin/env python3
"""Lab 45-B: a semantic cache can file the wrong minutes when two job texts are close."""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from semantic_cache import SemanticCache, cosine

# Two tickets a clerk would not call "the same job". The vectors are close on
# purpose, as a small-embedding model might make them. Token-identical prefix
# cache would *not* reuse the record, because the minutes text differs.
A_PROMPT = "Depot 14 lift 3 door stuck, waited 12 minutes."
B_PROMPT = "Depot 14 lift 3 door stuck, waited 45 minutes."
# Shared 4 dimensions for the shared words, last dim holds the minutes signal.
A_VEC = [1.0, 1.0, 1.0, 1.0, 0.12]
B_VEC = [1.0, 1.0, 1.0, 1.0, 0.45]
A_REC = {"equipment": "lift 3", "depot": "14", "minutes": 12, "fault": "door stuck"}
B_REC = {"equipment": "lift 3", "depot": "14", "minutes": 45, "fault": "door stuck"}

def main():
    sim = cosine(A_VEC, B_VEC)
    # Tight threshold: no false hit. Loose threshold: B looks up as A.
    tight = SemanticCache(threshold=0.999)
    tight.store(A_PROMPT, A_VEC, A_REC)
    t_hit = tight.lookup(B_PROMPT, B_VEC)
    loose = SemanticCache(threshold=0.90)
    loose.store(A_PROMPT, A_VEC, A_REC)
    l_hit = loose.lookup(B_PROMPT, B_VEC)
    assert t_hit is None, "tight threshold must miss"
    assert l_hit is not None and l_hit["record"]["minutes"] == 12
    false_hit = l_hit["record"]["minutes"] != B_REC["minutes"]
    assert false_hit
    out = {
        "passed": True,
        "cosine": round(sim, 6),
        "tight_hit": t_hit is not None,
        "loose_hit_minutes": l_hit["record"]["minutes"],
        "true_minutes": B_REC["minutes"],
        "false_hit": false_hit,
        "label": "toy vectors, not a target embedding model",
    }
    Path(__file__).with_name("results-45b.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
