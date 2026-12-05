"""A drain-then-switch plan. This module does not talk to a cluster."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RollbackPlan:
    steps: tuple[str, ...]
    expected_dest: str
    previous_dest: str
    notes: tuple[str, ...]

    def to_public(self) -> dict:
        return {
            "steps": list(self.steps),
            "expected_dest": self.expected_dest,
            "previous_dest": self.previous_dest,
            "notes": list(self.notes),
        }


def plan_rollback(*, running_dest: str, pin_dest: str, reason: str) -> RollbackPlan:
    if not pin_dest:
        raise ValueError("rollback refuses an empty pin")
    steps = (
        "stop proposing new writes; confirms already open stay with the person",
        "POST /drain and wait until in_flight is 0",
        f"switch the running target from {running_dest!r} to the deployment-note pin {pin_dest!r}",
        "join /health, /ready, and the target pin; refuse traffic if dest_match is false",
        "run the door canary and typography sabotage before opening writes",
        "stamp the deployment-note with the reason, the previous hash, the pin, and the time",
    )
    notes = (
        f"reason: {reason}",
        "this plan is a checklist, not a cluster call",
        "do not skip confirm while draining",
        "do not pull :latest to recover",
    )
    return RollbackPlan(steps=steps, expected_dest=pin_dest, previous_dest=running_dest, notes=notes)
