#!/usr/bin/env python3
"""Arithmetic for complete-record time. Not a target measurement unless inputs say so honestly."""
from __future__ import annotations
import argparse, json, sys

def estimate(ttft_ms, tpot_ms, n_out, overhead_ms=0, budget_ms=None,
             dest=None, dest_ttft=None, dest_tpot=None, as_measurement=False):
    complete_ms = float(ttft_ms) + float(tpot_ms) * float(n_out) + float(overhead_ms)
    model_ms = float(ttft_ms) + float(tpot_ms) * float(n_out)
    mixed = False
    if dest_ttft and dest_tpot and dest_ttft != dest_tpot:
        mixed = True
    if as_measurement and (mixed or not dest):
        as_measurement = False
        mixed = True or mixed
    out = {
        "complete_ms": round(complete_ms, 3),
        "model_ms": round(model_ms, 3),
        "overhead_ms": float(overhead_ms),
        "n_out": float(n_out),
        "ttft_ms": float(ttft_ms),
        "tpot_ms": float(tpot_ms),
        "met_budget": (complete_ms <= float(budget_ms)) if budget_ms is not None else None,
        "budget_ms": float(budget_ms) if budget_ms is not None else None,
        "dest": dest,
        "mixed_dests": mixed,
        "as_measurement": bool(as_measurement) and not mixed and bool(dest),
        "label": "arithmetic, not a Fieldnote target row unless as_measurement is true",
    }
    return out

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ttft-ms", type=float, required=True)
    p.add_argument("--tpot-ms", type=float, required=True)
    p.add_argument("--n-out", type=float, required=True)
    p.add_argument("--overhead-ms", type=float, default=0)
    p.add_argument("--budget-ms", type=float, default=None)
    p.add_argument("--dest", default=None)
    p.add_argument("--dest-ttft", default=None)
    p.add_argument("--dest-tpot", default=None)
    p.add_argument("--as-measurement", action="store_true")
    args = p.parse_args(argv)
    out = estimate(args.ttft_ms, args.tpot_ms, args.n_out, args.overhead_ms,
                   args.budget_ms, args.dest, args.dest_ttft, args.dest_tpot,
                   args.as_measurement)
    print(json.dumps(out, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
