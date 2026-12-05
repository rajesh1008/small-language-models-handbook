"""Comparisons that keep Q, danger, confirm, and deployment-note grain aligned."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


class MixedComparisonError(ValueError):
    pass


@dataclass(frozen=True)
class ComparisonCard:
    name: str
    dest: str
    q_name: str
    danger_cap: float
    confirm_on_writes: bool
    include_confirm_in_p95: bool
    setting: str
    complete: Optional[float] = None
    p95_ms: Optional[float] = None
    assumed: bool = False
    pending: bool = False
    reader_run: bool = False
    notes: tuple[str, ...] = ()

    def to_public(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dest": self.dest,
            "q_name": self.q_name,
            "danger_cap": self.danger_cap,
            "confirm_on_writes": self.confirm_on_writes,
            "include_confirm_in_p95": self.include_confirm_in_p95,
            "setting": self.setting,
            "complete": self.complete,
            "p95_ms": self.p95_ms,
            "assumed": self.assumed,
            "pending": self.pending,
            "reader_run": self.reader_run,
            "notes": list(self.notes),
        }


def refuse_mixed(cards: list[ComparisonCard]) -> list[str]:
    """Return refusals. An empty list means the cards may be shown together."""
    refusals: list[str] = []
    if len(cards) < 2:
        return refusals
    q = {c.q_name for c in cards}
    if len(q) > 1:
        refusals.append(f"mixed Q targets: {sorted(q)}")
    danger = {c.danger_cap for c in cards}
    if len(danger) > 1:
        refusals.append(f"mixed danger caps: {sorted(danger)}")
    confirm = {c.confirm_on_writes for c in cards}
    if len(confirm) > 1:
        refusals.append("confirm policy is not the same on every card")
    p95_grain = {c.include_confirm_in_p95 for c in cards}
    if len(p95_grain) > 1:
        refusals.append("p95 on one card includes confirm age and on another does not")
    for c in cards:
        if c.assumed and c.complete is not None:
            refusals.append(f"{c.name}: a complete-record figure is marked assumed; will not show it as measured")
        if c.pending and c.complete is not None:
            refusals.append(f"{c.name}: a complete-record figure is marked pending; will not invent a filled cell")
    return refusals


def assert_comparable(cards: list[ComparisonCard]) -> None:
    reasons = refuse_mixed(cards)
    if reasons:
        raise MixedComparisonError("; ".join(reasons))
