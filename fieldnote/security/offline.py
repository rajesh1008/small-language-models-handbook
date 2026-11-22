"""Airplane-test helpers: record egress attempts. No real sockets required."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class EgressLedger:
    """A test double the host must call instead of opening a network resource."""

    offline: bool = True
    attempts: list = field(default_factory=list)

    def connect(self, dest: str, reason: str = ""):
        self.attempts.append({"dest": dest, "reason": reason})
        if self.offline:
            raise ConnectionError(f"offline: blocked {dest}")
        return True

    def check_clean(self):
        if self.attempts:
            raise AssertionError(f"egress attempted: {self.attempts}")
        return True
