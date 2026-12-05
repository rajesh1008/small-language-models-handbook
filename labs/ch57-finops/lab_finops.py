"""Lab 57-A: arithmetic canaries for the Chapter 57 fixture. No energy meter."""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fieldnote.finops import Ledger, RateCard, assume, breakeven_volume, cost_per_success

IST = ZoneInfo("Asia/Kolkata")
OUT = Path(__file__).resolve().parent / "lab57a.json"


def main() -> None:
    rates = RateCard(
        kwh_usd=assume(0.12, "example tariff, not this box"),
        capex_usd=assume(1200.0, "example box"),
        years=4.0,
        hours_per_year=365.25 * 24,
        loaded_usd_per_hour=assume(40.0, "example people rate"),
        api_usd_per_mtok=assume(1.0, "example if a remote target is allowed"),
        remote_allowed=True,
        notes=["Lab 57-A fixtures. Not a Fieldnote electricity bill."],
    )
    led = Ledger(rates)
    req = led.request(
        seconds=2.0,
        watts_busy=assume(50.0, "example draw"),
        watts_idle=assume(15.0, "example idle"),
        utilisation=0.10,
        person_seconds=15.0,
        billed_output_tokens=0,
    )
    req_busy_only = led.request(
        seconds=2.0,
        watts_busy=assume(50.0, "example draw"),
        watts_idle=assume(15.0, "example idle"),
        utilisation=0.10,
        person_seconds=15.0,
        billed_output_tokens=0,
        charge_idle_share=False,
    )
    fallback = led.request(
        seconds=2.0,
        watts_busy=assume(50.0, "example draw"),
        watts_idle=assume(15.0, "example idle"),
        utilisation=0.10,
        person_seconds=15.0,
        billed_output_tokens=200,
    )
    local = led.local_year(
        n_requests=20_000,
        seconds=2.0,
        watts_busy=assume(50.0, "example draw"),
        watts_idle=assume(15.0, "example idle"),
        utilisation=0.10,
        person_seconds_per_request=15.0,
        confirm_share=0.30,
        fixed_usd=0.0,
    )
    remote = led.remote_year(
        n_requests=20_000,
        output_tokens_per_request=200,
        person_seconds_per_request=15.0,
        confirm_share=0.30,
        fixed_usd=50.0 * 12,
    )
    # Marginal and fixed for a volume-linear model used in the closed form:
    # local fixed = amort + idle electricity over the year (approx: full-year idle
    # plus the busy-minus-idle increment, but we take year totals at v=0 and v=1).
    local0 = led.local_year(0, 2.0, assume(50.0, "example draw"), assume(15.0, "example idle"), 0.10, 15.0, 0.30)
    local1 = led.local_year(1, 2.0, assume(50.0, "example draw"), assume(15.0, "example idle"), 0.10, 15.0, 0.30)
    remote0 = led.remote_year(0, 200, 15.0, 0.30, fixed_usd=50 * 12)
    remote1 = led.remote_year(1, 200, 15.0, 0.30, fixed_usd=50 * 12)
    ev = breakeven_volume(
        local_fixed=local0.total_usd,
        local_marginal=local1.total_usd - local0.total_usd,
        remote_fixed=remote0.total_usd,
        remote_marginal=remote1.total_usd - remote0.total_usd,
        remote_allowed=True,
    )
    forbidden = RateCard(
        kwh_usd=rates.kwh_usd,
        capex_usd=rates.capex_usd,
        years=rates.years,
        hours_per_year=rates.hours_per_year,
        loaded_usd_per_hour=rates.loaded_usd_per_hour,
        api_usd_per_mtok=rates.api_usd_per_mtok,
        remote_allowed=False,
    )
    ev_forbidden = breakeven_volume(
        local_fixed=local0.total_usd,
        local_marginal=local1.total_usd - local0.total_usd,
        remote_fixed=remote0.total_usd,
        remote_marginal=remote1.total_usd - remote0.total_usd,
        remote_allowed=False,
    )
    # Ten successful tasks on a $1.00 slice (fixture).
    cps = cost_per_success(1.00, 10)

    payload = {
        "lab": "57-A",
        "stamp": datetime.now(IST).strftime("%Y-%m-%d %H:%M IST (India time)"),
        "kind": "arithmetic fixture, not a Fieldnote electricity bill",
        "rates": rates.to_public(),
        "request_with_idle_share": req.to_public(),
        "request_busy_only": req_busy_only.to_public(),
        "request_with_200_token_fallback": fallback.to_public(),
        "local_year_20000": local.to_public(),
        "remote_year_20000": remote.to_public(),
        "breakeven": ev,
        "breakeven_when_remote_forbidden": ev_forbidden,
        "cost_per_success_1usd_10ok": cps,
        "local_fixed": local0.total_usd,
        "local_marginal": local1.total_usd - local0.total_usd,
        "remote_fixed": remote0.total_usd,
        "remote_marginal": remote1.total_usd - remote0.total_usd,
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
