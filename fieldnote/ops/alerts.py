"""Evaluate a joined snapshot against named thresholds. No invented Fieldnote rates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class Alert:
    severity: str  # page, ticket, rollback, ok
    code: str
    message: str


def evaluate(
    *,
    dest_match: bool,
    ready: bool,
    accepting: bool,
    p95_ms: Optional[float] = None,
    p95_budget_ms: Optional[float] = None,
    wrong_route_to_door: Optional[int] = None,
    egress_attempts: Optional[int] = None,
    in_flight: Optional[int] = None,
    max_in_flight: Optional[int] = None,
) -> list[Alert]:
    alerts: list[Alert] = []
    if not dest_match:
        alerts.append(Alert("rollback", "target_mismatch",
                            "running target does not match the deployment-note pin; roll back or stop writes"))
    if wrong_route_to_door is not None and wrong_route_to_door > 0:
        alerts.append(Alert("rollback", "danger_cap",
                            "wrong-route-to-door is above the danger cap of zero; stop writes and roll back"))
    if egress_attempts is not None and egress_attempts > 0:
        alerts.append(Alert("rollback", "egress",
                            "egress ledger recorded an attempt; treat as an airplane-test failure"))
    if not ready:
        alerts.append(Alert("page", "not_ready", "ready is false"))
    if not accepting:
        alerts.append(Alert("ticket", "draining", "target is not accepting new tickets"))
    if p95_ms is not None and p95_budget_ms is not None and p95_ms > p95_budget_ms:
        alerts.append(Alert("page", "p95",
                            f"p95 {p95_ms} ms exceeds budget {p95_budget_ms} ms"))
    if (
        in_flight is not None
        and max_in_flight is not None
        and max_in_flight > 0
        and in_flight >= max_in_flight
    ):
        alerts.append(Alert("page", "saturated", "in_flight has reached the concurrency cap"))
    if not alerts:
        alerts.append(Alert("ok", "ok", "no alert rule fired"))
    return alerts
