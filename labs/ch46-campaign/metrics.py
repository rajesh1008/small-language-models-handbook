#!/usr/bin/env python3
"""Goodput, complete-record rate, and percentile latencies from a campaign JSONL."""
from __future__ import annotations
import json, math
from pathlib import Path


def percentile(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    ys = sorted(xs)
    if p <= 0:
        return ys[0]
    if p >= 100:
        return ys[-1]
    k = (len(ys) - 1) * (p / 100.0)
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return ys[int(k)]
    return ys[f] * (c - k) + ys[c] * (k - f)


def summarise(path: Path, budget_ms: float) -> dict:
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    dests = {r["dest"] for r in rows}
    if len(dests) != 1:
        raise ValueError(f"need exactly one target, got {sorted(dests)}")
    dest = dests.pop()
    n = len(rows)
    complete = [r for r in rows if r.get("complete")]
    lat = [float(r["latency_ms"]) for r in rows if "latency_ms" in r]
    under = [r for r in rows if r.get("complete") and float(r["latency_ms"]) <= budget_ms]
    window_s = (max(lat) - min(lat)) / 1000.0 if len(lat) >= 2 else None
    # Arrival window is a target fact the JSONL may also name.
    duration_s = float(rows[0]["window_s"]) if rows and "window_s" in rows[0] else window_s
    return {
        "dest": dest,
        "n": n,
        "complete_records": len(complete),
        "complete_rate": round(len(complete) / n, 4) if n else None,
        "goodput_under_budget": len(under),
        "goodput_rate": round(len(under) / n, 4) if n else None,
        "p50_ms": None if not lat else round(percentile(lat, 50), 1),
        "p95_ms": None if not lat else round(percentile(lat, 95), 1),
        "p99_ms": None if not lat else round(percentile(lat, 99), 1),
        "budget_ms": budget_ms,
        "window_s": duration_s,
        "label": "summarised from a one-target JSONL, not an invented 135M timing",
    }
