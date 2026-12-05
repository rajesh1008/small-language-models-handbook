#!/usr/bin/env python3
"""Figure 46.2. A throughput-latency sketch from the two fixture targets, labelled as a fixture."""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import summarise

def main():
    here = Path(__file__).resolve().parent
    rows = []
    for name in ("slice-fixture-baseline.jsonl", "slice-fixture-chunked.jsonl"):
        s = summarise(here / name, budget_ms=1200)
        rows.append(s)
    fig, ax = plt.subplots(figsize=(8, 5))
    for s, marker in zip(rows, ("o", "s")):
        ax.scatter(s["p95_ms"], s["goodput_rate"], s=80, marker=marker, label=s["dest"])
        ax.annotate(s["dest"], (s["p95_ms"], s["goodput_rate"]), textcoords="offset points", xytext=(8, 6))
    ax.set_xlabel("p95 latency (ms), fixture")
    ax.set_ylabel("Goodput rate under 1200 ms budget, fixture")
    ax.set_title("Fixture frontier, not a 135M target measurement")
    ax.legend()
    ax.grid(True, alpha=0.3)
    out = here / "fig-46-2-frontier.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    # Also copy under the book's plot naming if later collected
    print(json.dumps({"wrote": str(out), "rows": rows, "label": "fixture, not a 135M target"}, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
