"""Chapter 1: compare three ways to serve Fieldnote's 1,000 daily questions.

All prices are illustrative inputs, in US dollars, as of November 2026.
Change them on the command line; the point is the shape of the comparison.
"""
import argparse


def api_cost(requests, in_tok, out_tok, usd_per_m_in, usd_per_m_out):
    return requests * (in_tok * usd_per_m_in + out_tok * usd_per_m_out) / 1e6


def owned_cost_per_day(hardware_usd, life_days, watts, hours, usd_per_kwh):
    return hardware_usd / life_days + watts / 1000 * hours * usd_per_kwh


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--requests", type=int, default=1000)
    p.add_argument("--in-tokens", type=int, default=1500)
    p.add_argument("--out-tokens", type=int, default=300)
    p.add_argument("--api-in", type=float, default=3.00, help="USD per million input tokens")
    p.add_argument("--api-out", type=float, default=15.00, help="USD per million output tokens")
    p.add_argument("--api-latency", type=float, default=2.4, help="seconds, incl. network")
    a = p.parse_args(argv)

    rows = [
        ("frontier API", api_cost(a.requests, a.in_tokens, a.out_tokens, a.api_in, a.api_out), a.api_latency, "leaves the building"),
        ("9B on depot GPU box", owned_cost_per_day(4200, 3 * 365, 450, 10, 0.30), 1.1, "stays in the depot"),
        ("2B on technician laptop", owned_cost_per_day(0, 1, 35, 2, 0.30), 3.0, "stays on the device"),
    ]
    print(f"{'option':26}{'USD/day':>10}{'USD/1k req':>12}{'latency s':>11}  data")
    for name, usd, lat, data in rows:
        print(f"{name:26}{usd:10.2f}{usd / a.requests * 1000:12.2f}{lat:11.1f}  {data}")
    return rows


if __name__ == "__main__":
    main()
