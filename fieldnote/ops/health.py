"""Join /health, /ready, /metrics with the deployment-note pin."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class HealthJoin:
    ok: bool
    dest_match: bool
    ready: bool
    accepting: bool
    reasons: tuple[str, ...]
    snapshot: dict

    def to_public(self) -> dict:
        return {
            "ok": self.ok,
            "dest_match": self.dest_match,
            "ready": self.ready,
            "accepting": self.accepting,
            "reasons": list(self.reasons),
            "snapshot": self.snapshot,
        }


def join_health(
    health: dict[str, Any],
    ready: dict[str, Any],
    metrics: Optional[dict[str, Any]],
    expected_dest: str,
) -> HealthJoin:
    reasons: list[str] = []
    got = health.get("dest") or ready.get("dest")
    dest_match = str(got) == str(expected_dest) and bool(expected_dest)
    if not expected_dest:
        reasons.append("expected target pin is missing")
        dest_match = False
    elif not dest_match:
        reasons.append(f"target mismatch: running {got!r} expected {expected_dest!r}")
    ready_ok = bool(ready.get("ready"))
    accepting = bool(ready.get("accepting", True))
    if not ready_ok:
        reasons.append("ready is false")
    if not accepting:
        reasons.append("target is draining or not accepting")
    if health.get("status") not in {"ok", "healthy", None} and health.get("ok") is not True:
        if health.get("status") not in (None,):
            reasons.append(f"health status {health.get('status')!r}")
    ok = dest_match and ready_ok and accepting and not any(
        r.startswith("health status") for r in reasons
    )
    # target mismatch or not ready always fails
    ok = dest_match and ready_ok and accepting
    snap = {"health": health, "ready": ready, "metrics": metrics or {}, "expected_dest": expected_dest}
    return HealthJoin(ok=ok, dest_match=dest_match, ready=ready_ok, accepting=accepting,
                      reasons=tuple(reasons), snapshot=snap)
