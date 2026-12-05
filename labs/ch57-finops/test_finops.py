"""Chapter 57 calculator canaries."""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest

from fieldnote.finops import (
    Ledger,
    RateCard,
    assume,
    breakeven_volume,
    cost_per_success,
    joules,
    kwh,
)


def test_joules_and_kwh():
    assert joules(50, 2) == 100.0
    assert abs(kwh(100) - 100 / 3.6e6) < 1e-15


def test_assume_requires_note():
    with pytest.raises(ValueError):
        assume(0.12, "  ")
    a = assume(0.12, "example tariff")
    assert float(a) == 0.12
    assert a.note == "example tariff"


def test_worked_request_example():
    rates = RateCard(
        kwh_usd=assume(0.12, "example tariff, not this box"),
        capex_usd=assume(1200.0, "example box"),
        years=4.0,
        hours_per_year=365.25 * 24,
        loaded_usd_per_hour=assume(40.0, "example people rate"),
        api_usd_per_mtok=assume(1.0, "example if a remote target is allowed"),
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
    assert abs(req.energy_joules - 100.0) < 1e-12
    assert abs(req.electricity_usd - (100 / 3.6e6) * 0.12) < 1e-16
    hourly = 1200.0 / (4.0 * 365.25 * 24)
    busy = hourly * (2.0 / 3600.0)
    assert abs(req.amortised_busy_usd - busy) < 1e-16
    assert abs(req.amortised_idle_share_usd - busy * 9.0) < 1e-16
    assert abs(req.people_usd - 40.0 * (15.0 / 3600.0)) < 1e-16
    assert req.billed_usd == 0.0
    assert any("example tariff" in t for t in req.assumed_terms)
    # people dominate
    assert req.people_usd > req.electricity_usd
    assert req.people_usd > (req.amortised_busy_usd + req.amortised_idle_share_usd)


def test_cost_per_success_refuses_zero():
    with pytest.raises(ValueError):
        cost_per_success(1.0, 0)
    assert abs(cost_per_success(10.0, 4) - 2.5) < 1e-12


def test_remote_forbidden_has_no_breakeven():
    rates = RateCard(
        kwh_usd=0.12,
        capex_usd=1200.0,
        years=4.0,
        hours_per_year=365.25 * 24,
        loaded_usd_per_hour=40.0,
        api_usd_per_mtok=1.0,
        remote_allowed=False,
    )
    y = Ledger(rates).remote_year(20000, 200, 15, 0.3, fixed_usd=50 * 12)
    assert y.allowed is False
    assert y.total_usd == 0.0
    ev = breakeven_volume(400, 0.1, 600, 0.01, remote_allowed=False)
    assert ev["volume"] is None
    assert "not allowed" in ev["reason"]


def test_breakeven_closed_form():
    ev = breakeven_volume(local_fixed=400.0, local_marginal=0.05, remote_fixed=600.0, remote_marginal=0.20)
    # v* = (400-600)/(0.20-0.05) = -200/0.15 < 0
    assert ev["volume"] is None
    ev2 = breakeven_volume(local_fixed=1200.0, local_marginal=0.05, remote_fixed=600.0, remote_marginal=0.20)
    assert ev2["volume"] is not None
    assert abs(ev2["volume"] - (1200 - 600) / (0.20 - 0.05)) < 1e-12


def test_local_year_fits_or_raises():
    rates = RateCard(
        kwh_usd=0.12,
        capex_usd=1200.0,
        years=4.0,
        hours_per_year=100.0,
        loaded_usd_per_hour=40.0,
        api_usd_per_mtok=1.0,
    )
    led = Ledger(rates)
    with pytest.raises(ValueError, match="busy hours"):
        led.local_year(
            n_requests=1_000_000,
            seconds=2.0,
            watts_busy=50,
            watts_idle=15,
            utilisation=0.1,
            person_seconds_per_request=15,
            confirm_share=0.3,
        )
