"""Chapter 1, fixed version: latency and capacity now depend on the token mix.

v1 treated latency as a constant and assumed one box could serve any volume.
v2 derives latency from prefill and decode speeds, and buys enough boxes
to serve the day's requests inside the operating hours.
All speeds and prices are illustrative inputs, as of November 2026.
"""
import argparse
import math
from dataclasses import dataclass


@dataclass
class Option:
    name: str
    prefill_tps: float   # input tokens per second, one request
    decode_tps: float    # output tokens per second, one request
    overhead_s: float    # network, queueing, runtime start
    slots: int           # requests served concurrently per box (0 = per user device)
    box_usd: float       # purchase price per box
    watts: float


def latency_s(o, in_tok, out_tok):
    return o.overhead_s + in_tok / o.prefill_tps + out_tok / o.decode_tps


def boxes_needed(o, requests, in_tok, out_tok, hours):
    if o.slots == 0:
        return 0
    per_box = o.slots * hours * 3600 / latency_s(o, in_tok, out_tok)
    return math.ceil(requests / per_box)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--requests", type=int, default=1000)
    p.add_argument("--in-tokens", type=int, default=1500)
    p.add_argument("--out-tokens", type=int, default=300)
    p.add_argument("--api-in", type=float, default=3.00)
    p.add_argument("--api-out", type=float, default=15.00)
    p.add_argument("--hours", type=float, default=10)
    p.add_argument("--usd-per-kwh", type=float, default=0.30)
    p.add_argument("--latency-budget", type=float, default=8.0)
    a = p.parse_args(argv)

    api = Option("frontier API", 6000, 90, 0.8, 0, 0, 0)
    depot = Option("9B on depot GPU box", 3000, 55, 0.05, 8, 4200, 450)
    laptop = Option("2B on technician laptop", 400, 40, 0.0, 0, 0, 35)

    api_usd = a.requests * (a.in_tokens * a.api_in + a.out_tokens * a.api_out) / 1e6
    n = boxes_needed(depot, a.requests, a.in_tokens, a.out_tokens, a.hours)
    depot_usd = n * (depot.box_usd / (3 * 365) + depot.watts / 1000 * a.hours * a.usd_per_kwh)
    busy_h = a.requests * latency_s(laptop, a.in_tokens, a.out_tokens) / 3600
    laptop_usd = laptop.watts / 1000 * busy_h * a.usd_per_kwh

    print(f"{'option':26}{'USD/day':>9}{'USD/1k':>9}{'latency s':>11}{'boxes':>7}  verdict")
    rows = []
    for o, usd, boxes in ((api, api_usd, "-"), (depot, depot_usd, n), (laptop, laptop_usd, "-")):
        lat = latency_s(o, a.in_tokens, a.out_tokens)
        ok = "ok" if lat <= a.latency_budget else "TOO SLOW"
        print(f"{o.name:26}{usd:9.2f}{usd / a.requests * 1000:9.2f}{lat:11.1f}{boxes!s:>7}  {ok}")
        rows.append((o.name, usd, lat, boxes, ok))
    return rows


if __name__ == "__main__":
    main()
