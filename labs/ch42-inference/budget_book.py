#!/usr/bin/env python3
"""Print the paper budget rows used in Chapter 42. Not target measurements."""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from estimate_time import estimate

ROWS = [
    dict(name="warm-canary", ttft_ms=200, tpot_ms=20, n_out=40, overhead_ms=50, budget_ms=1200),
    dict(name="slow-ttft", ttft_ms=600, tpot_ms=20, n_out=40, overhead_ms=50, budget_ms=1200),
    dict(name="hits-cap", ttft_ms=200, tpot_ms=20, n_out=72, overhead_ms=50, budget_ms=1200),
    dict(name="short-reply", ttft_ms=200, tpot_ms=20, n_out=20, overhead_ms=50, budget_ms=1200),
    dict(name="tighter-budget", ttft_ms=200, tpot_ms=20, n_out=40, overhead_ms=50, budget_ms=1000),
    dict(name="plus-400ms-queue", ttft_ms=200, tpot_ms=20, n_out=40, overhead_ms=450, budget_ms=1200),
]

def main():
    out = []
    for row in ROWS:
        rec = dict(row)
        name = rec.pop("name")
        e = estimate(**rec)
        e["name"] = name
        out.append(e)
    print(json.dumps(out, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
