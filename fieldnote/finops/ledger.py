"""Arithmetic for request cost, cost per success, and TCO years."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

JOULES_PER_KWH = 3.6e6


@dataclass(frozen=True)
class Assumed:
    """A numeric input that must not be reported as a measurement."""

    value: float
    note: str

    def __float__(self) -> float:
        return float(self.value)


def assume(value: float, note: str) -> Assumed:
    if not note or not str(note).strip():
        raise ValueError("assume() requires a deployment-note explaining the assumption")
    return Assumed(value=float(value), note=str(note).strip())


def _num(x: Any) -> float:
    if isinstance(x, Assumed):
        return float(x.value)
    return float(x)


def _is_assumed(x: Any) -> bool:
    return isinstance(x, Assumed)


def joules(watts: Any, seconds: Any) -> float:
    if _num(seconds) < 0 or _num(watts) < 0:
        raise ValueError("watts and seconds must be non-negative")
    return _num(watts) * _num(seconds)


def kwh(energy_joules: Any) -> float:
    if _num(energy_joules) < 0:
        raise ValueError("joules must be non-negative")
    return _num(energy_joules) / JOULES_PER_KWH


def cost_per_success(total_usd: Any, n_success: int) -> float:
    if int(n_success) <= 0:
        raise ValueError("cost per success refuses n_success <= 0")
    return _num(total_usd) / int(n_success)


@dataclass
class RateCard:
    kwh_usd: Any
    capex_usd: Any
    years: float
    hours_per_year: float
    loaded_usd_per_hour: Any
    api_usd_per_mtok: Any
    remote_allowed: bool = True
    notes: list[str] = field(default_factory=list)

    def amortised_usd_per_hour(self) -> float:
        years = float(self.years)
        hours = float(self.hours_per_year)
        if years <= 0 or hours <= 0:
            raise ValueError("years and hours_per_year must be positive")
        return _num(self.capex_usd) / (years * hours)

    def to_public(self) -> dict[str, Any]:
        def pub(x: Any, name: str) -> dict[str, Any]:
            if isinstance(x, Assumed):
                return {"value": x.value, "assumed": True, "note": x.note, "name": name}
            return {"value": _num(x), "assumed": False, "name": name}

        return {
            "kwh_usd": pub(self.kwh_usd, "kwh_usd"),
            "capex_usd": pub(self.capex_usd, "capex_usd"),
            "years": self.years,
            "hours_per_year": self.hours_per_year,
            "loaded_usd_per_hour": pub(self.loaded_usd_per_hour, "loaded_usd_per_hour"),
            "api_usd_per_mtok": pub(self.api_usd_per_mtok, "api_usd_per_mtok"),
            "remote_allowed": self.remote_allowed,
            "amortised_usd_per_hour": self.amortised_usd_per_hour(),
            "notes": list(self.notes),
        }


@dataclass
class RequestCost:
    seconds: float
    electricity_usd: float
    amortised_busy_usd: float
    amortised_idle_share_usd: float
    people_usd: float
    billed_usd: float
    energy_joules: float
    energy_kwh: float
    utilisation: float
    assumed_terms: list[str]
    notes: list[str] = field(default_factory=list)

    @property
    def total_usd(self) -> float:
        return (
            self.electricity_usd
            + self.amortised_busy_usd
            + self.amortised_idle_share_usd
            + self.people_usd
            + self.billed_usd
        )

    def to_public(self) -> dict[str, Any]:
        d = asdict(self)
        d["total_usd"] = self.total_usd
        return d


@dataclass
class YearCost:
    kind: str
    n_requests: float
    electricity_usd: float
    amortised_usd: float
    people_usd: float
    billed_usd: float
    fixed_usd: float
    assumed_terms: list[str]
    notes: list[str] = field(default_factory=list)
    allowed: bool = True
    reason: Optional[str] = None

    @property
    def total_usd(self) -> float:
        return (
            self.electricity_usd
            + self.amortised_usd
            + self.people_usd
            + self.billed_usd
            + self.fixed_usd
        )

    def to_public(self) -> dict[str, Any]:
        d = asdict(self)
        d["total_usd"] = self.total_usd
        return d


class Ledger:
    def __init__(self, rates: RateCard):
        self.rates = rates

    def request(
        self,
        seconds: float,
        watts_busy: Any,
        watts_idle: Any,
        utilisation: float,
        person_seconds: float = 0.0,
        billed_output_tokens: float = 0.0,
        charge_idle_share: bool = True,
    ) -> RequestCost:
        if seconds < 0 or utilisation <= 0 or utilisation > 1:
            raise ValueError("seconds must be >= 0 and utilisation in (0, 1]")
        if person_seconds < 0 or billed_output_tokens < 0:
            raise ValueError("person_seconds and billed_output_tokens must be >= 0")

        assumed: list[str] = []
        for name, val in (
            ("kwh_usd", self.rates.kwh_usd),
            ("capex_usd", self.rates.capex_usd),
            ("loaded_usd_per_hour", self.rates.loaded_usd_per_hour),
            ("api_usd_per_mtok", self.rates.api_usd_per_mtok),
            ("watts_busy", watts_busy),
            ("watts_idle", watts_idle),
        ):
            if _is_assumed(val):
                assumed.append(f"{name}: {val.note}")

        energy_j = joules(watts_busy, seconds)
        energy_k = kwh(energy_j)
        elec = energy_k * _num(self.rates.kwh_usd)
        hourly = self.rates.amortised_usd_per_hour()
        busy = hourly * (seconds / 3600.0)
        # Idle share: remaining ownership seconds around this request, if Fieldnote
        # pays for the year and utilisation is the busy fraction.
        idle_share = 0.0
        if charge_idle_share:
            idle_share = busy * (1.0 / utilisation - 1.0)
        people = _num(self.rates.loaded_usd_per_hour) * (person_seconds / 3600.0)
        billed = _num(self.rates.api_usd_per_mtok) * (billed_output_tokens / 1e6)
        return RequestCost(
            seconds=float(seconds),
            electricity_usd=elec,
            amortised_busy_usd=busy,
            amortised_idle_share_usd=idle_share,
            people_usd=people,
            billed_usd=billed,
            energy_joules=energy_j,
            energy_kwh=energy_k,
            utilisation=float(utilisation),
            assumed_terms=assumed,
            notes=[],
        )

    def local_year(
        self,
        n_requests: float,
        seconds: float,
        watts_busy: Any,
        watts_idle: Any,
        utilisation: float,
        person_seconds_per_request: float,
        confirm_share: float,
        fixed_usd: float = 0.0,
    ) -> YearCost:
        if not (0.0 <= confirm_share <= 1.0):
            raise ValueError("confirm_share must be in [0, 1]")
        if n_requests < 0 or fixed_usd < 0:
            raise ValueError("n_requests and fixed_usd must be >= 0")
        hours = float(self.rates.hours_per_year)
        # Electricity: busy energy plus idle draw over the un-busy hours of the year.
        busy_hours = n_requests * seconds / 3600.0
        if busy_hours > hours + 1e-9:
            raise ValueError("busy hours exceed hours_per_year; volume does not fit this box")
        idle_hours = max(0.0, hours - busy_hours)
        # If utilisation is a reserved target, idle still exists on the year.
        energy_j = joules(watts_busy, n_requests * seconds) + joules(watts_idle, idle_hours * 3600.0)
        energy_k = kwh(energy_j)
        elec = energy_k * _num(self.rates.kwh_usd)
        amort = _num(self.rates.capex_usd) / float(self.rates.years)
        people = (
            n_requests
            * confirm_share
            * person_seconds_per_request
            / 3600.0
            * _num(self.rates.loaded_usd_per_hour)
        )
        assumed = [
            f"{n}: {v.note}"
            for n, v in (
                ("kwh_usd", self.rates.kwh_usd),
                ("capex_usd", self.rates.capex_usd),
                ("loaded_usd_per_hour", self.rates.loaded_usd_per_hour),
                ("watts_busy", watts_busy),
                ("watts_idle", watts_idle),
            )
            if _is_assumed(v)
        ]
        return YearCost(
            kind="local",
            n_requests=float(n_requests),
            electricity_usd=elec,
            amortised_usd=amort,
            people_usd=people,
            billed_usd=0.0,
            fixed_usd=float(fixed_usd),
            assumed_terms=assumed,
        )

    def remote_year(
        self,
        n_requests: float,
        output_tokens_per_request: float,
        person_seconds_per_request: float,
        confirm_share: float,
        fixed_usd: float = 0.0,
    ) -> YearCost:
        if not self.rates.remote_allowed:
            return YearCost(
                kind="remote",
                n_requests=float(n_requests),
                electricity_usd=0.0,
                amortised_usd=0.0,
                people_usd=0.0,
                billed_usd=0.0,
                fixed_usd=0.0,
                assumed_terms=[],
                allowed=False,
                reason="remote target is not allowed on this rate card; no break-even against a forbidden target",
            )
        if n_requests < 0 or output_tokens_per_request < 0 or fixed_usd < 0:
            raise ValueError("volume, tokens, and fixed_usd must be >= 0")
        if not (0.0 <= confirm_share <= 1.0):
            raise ValueError("confirm_share must be in [0, 1]")
        billed = n_requests * output_tokens_per_request / 1e6 * _num(self.rates.api_usd_per_mtok)
        people = (
            n_requests
            * confirm_share
            * person_seconds_per_request
            / 3600.0
            * _num(self.rates.loaded_usd_per_hour)
        )
        assumed = [
            f"{n}: {v.note}"
            for n, v in (
                ("api_usd_per_mtok", self.rates.api_usd_per_mtok),
                ("loaded_usd_per_hour", self.rates.loaded_usd_per_hour),
            )
            if _is_assumed(v)
        ]
        return YearCost(
            kind="remote",
            n_requests=float(n_requests),
            electricity_usd=0.0,
            amortised_usd=0.0,
            people_usd=people,
            billed_usd=billed,
            fixed_usd=float(fixed_usd),
            assumed_terms=assumed,
            allowed=True,
        )


def breakeven_volume(
    local_fixed: float,
    local_marginal: float,
    remote_fixed: float,
    remote_marginal: float,
    remote_allowed: bool = True,
) -> dict[str, Any]:
    """v* = (F_L - F_R) / (m_R - m_L) when a positive crossing exists."""
    if not remote_allowed:
        return {
            "volume": None,
            "reason": "remote target is not allowed; no break-even against a forbidden target",
        }
    denom = remote_marginal - local_marginal
    numer = local_fixed - remote_fixed
    if abs(denom) < 1e-18:
        if numer <= 0:
            return {
                "volume": 0.0,
                "reason": "parallel slopes; local is already cheaper at volume 0, or equal",
            }
        return {
            "volume": None,
            "reason": "parallel slopes; local never cheaper at these inputs",
        }
    v = numer / denom
    if v < 0:
        return {
            "volume": None,
            "reason": "crossing is at negative volume; one target is cheaper at all positive volume",
            "signed_volume": v,
        }
    return {"volume": v, "reason": "crossing at this volume given the named inputs"}
