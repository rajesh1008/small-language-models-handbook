#!/usr/bin/env python3
"""Benchmark candidate targets from recorded slices (Chapter 43).

Does not launch a model. It reads JSONL slices with TTFT, TPOT or complete_ms,
schema_ok, and filed flags, then prints goodput and cost-per-success arithmetic.
Mixing targets in one file is refused.
"""
from __future__ import annotations

import argparse, json, statistics, sys
from pathlib import Path


def load_slice(path: Path):
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    dests = {r.get("dest") for r in rows}
    if len(dests) != 1 or dests == {None}:
        raise SystemExit(f"slice must name exactly one target, saw {dests}")
    return rows, dests.pop()


def summarise(rows, box_cost_per_hour=None, hours=None, budget_ms=None):
    n = len(rows)
    filed = [r for r in rows if r.get("filed") or r.get("schema_ok")]
    if budget_ms is not None:
        successes = [r for r in filed if r.get("complete_ms", float("inf")) <= budget_ms]
    else:
        successes = filed
    completes = [float(r["complete_ms"]) for r in rows if r.get("complete_ms") is not None]
    out = {
        "n": n,
        "filed": len(filed),
        "successes": len(successes),
        "goodput_per_ticket": round(len(successes) / n, 3) if n else 0.0,
        "complete_p50_ms": round(statistics.median(completes), 1) if completes else None,
        "complete_p95_ms": round(sorted(completes)[max(int(0.95 * len(completes)) - 1, 0)], 1) if completes else None,
        "budget_ms": budget_ms,
        "label": "slice arithmetic, not a new target measurement",
    }
    if box_cost_per_hour is not None and hours is not None and successes:
        out["cost_per_success"] = round(float(box_cost_per_hour) * float(hours) / len(successes), 6)
    elif box_cost_per_hour is not None and hours is not None:
        out["cost_per_success"] = None
        out["cost_note"] = "undefined when successes is 0"
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("slice")
    p.add_argument("--budget-ms", type=float, default=None)
    p.add_argument("--box-cost-per-hour", type=float, default=None)
    p.add_argument("--hours", type=float, default=None)
    args = p.parse_args(argv)
    rows, dest = load_slice(Path(args.slice))
    out = summarise(rows, args.box_cost_per_hour, args.hours, args.budget_ms)
    out["dest"] = dest
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
