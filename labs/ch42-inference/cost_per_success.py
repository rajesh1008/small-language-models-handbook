#!/usr/bin/env python3
"""Cost per successful ticket. Paper arithmetic, not a Fieldnote invoice."""
from __future__ import annotations
import argparse, json

def cost_per_success(box_cost_per_hour, hours, successful, licence=0.0, clerk_hours=0.0, clerk_rate=0.0):
    if successful <= 0:
        raise SystemExit("successful must be positive; cost per success is undefined if goodput is zero")
    box = float(box_cost_per_hour) * float(hours) + float(licence)
    clerk = float(clerk_hours) * float(clerk_rate)
    total = box + clerk
    return {
        "box_plus_licence": round(box, 4),
        "clerk": round(clerk, 4),
        "total": round(total, 4),
        "successful": int(successful),
        "cost_per_success": round(total / successful, 6),
        "label": "arithmetic, not a target invoice",
    }

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--box-cost-per-hour", type=float, required=True)
    p.add_argument("--hours", type=float, required=True)
    p.add_argument("--successful", type=int, required=True)
    p.add_argument("--licence", type=float, default=0)
    p.add_argument("--clerk-hours", type=float, default=0)
    p.add_argument("--clerk-rate", type=float, default=0)
    args = p.parse_args(argv)
    print(json.dumps(cost_per_success(args.box_cost_per_hour, args.hours, args.successful,
                                      args.licence, args.clerk_hours, args.clerk_rate), indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
