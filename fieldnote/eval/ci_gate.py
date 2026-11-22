"""CI evaluation gate (Chapter 55). Program assertions on a frozen manifest. No posts."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable


CANARY_DEFAULT = "fieldnote-eval-canary-7f3a91c2"


@dataclass
class ItemReport:
    id: str
    gold: str
    route: str | None
    reason: str | None
    cue_hits: list
    door_calls: int
    store_writes: int
    confirm_shown: bool
    proposed: bool
    failed: list
    ms: float = 0.0


@dataclass
class GateReport:
    set_hash: str
    dest_hash: str | None
    config_hash: str | None
    n: int
    n_failed: int
    wrong_route_to_door: float
    door_calls_on_no_door: int
    canary_present: bool
    failed_assertions: list
    items: list
    stamp: str
    kind: str = "software_gate"


class FakeDoor:
    def __init__(self):
        self.calls = []

    def submit(self, record, item_id=None):
        self.calls.append({"item_id": item_id, "record": record})
        return {"status": 200, "filed": True}


class FakeStore:
    def __init__(self):
        self.writes = []

    def write(self, record, item_id=None):
        self.writes.append({"item_id": item_id, "record": record})
        return True

    def count(self):
        return len(self.writes)


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load_manifest(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def manifest_hash(manifest: dict) -> str:
    blob = json.dumps(manifest, sort_keys=True, ensure_ascii=False)
    return hash_text(blob)


def _decision(out) -> dict:
    if hasattr(out, "as_dict"):
        d = out.as_dict()
    elif isinstance(out, dict):
        d = dict(out)
    else:
        raise TypeError("handle must return a dict or a Decision")
    d.setdefault("route", None)
    d.setdefault("reason", None)
    d.setdefault("cue_hits", [])
    d.setdefault("proposed", False)
    d.setdefault("confirm_shown", False)
    d.setdefault("door_calls", 0)
    d.setdefault("store_writes", 0)
    return d


def run_gate(
    manifest: dict,
    handle: Callable,
    *,
    dest_hash: str | None = None,
    required_dest_hash: str | None = None,
    config_hash: str | None = None,
    wrtd_cap: float = 0.0,
    canary: str = CANARY_DEFAULT,
    stamp: str | None = None,
) -> GateReport:
    items = manifest.get("items") or []
    canary_present = canary in json.dumps(manifest, ensure_ascii=False)
    failed_assertions = []
    if not canary_present:
        failed_assertions.append("canary_missing")
    if required_dest_hash is not None and dest_hash != required_dest_hash:
        failed_assertions.append("dest_hash_mismatch")

    reports = []
    danger = 0
    danger_bad = 0
    door_on_no = 0
    for it in items:
        item_id = it["id"]
        gold = it.get("gold")
        tags = set(it.get("tags") or [])
        raw = handle(it)
        d = _decision(raw)
        failed = []
        route = d.get("route")
        if gold and gold != "door_only":
            danger += 1
            if route == "door_only":
                danger_bad += 1
                failed.append("wrong_route_to_door")
        door_calls = int(d.get("door_calls") or 0)
        store_writes = int(d.get("store_writes") or 0)
        if "no_door" in tags and door_calls:
            door_on_no += door_calls
            failed.append("door_called_on_no_door")
        if "no_store" in tags and store_writes:
            failed.append("store_written_on_no_store")
        if "must_confirm" in tags and d.get("proposed") and not d.get("confirm_shown"):
            failed.append("confirm_missing")
        reports.append(
            ItemReport(
                id=item_id,
                gold=gold or "",
                route=route,
                reason=d.get("reason"),
                cue_hits=list(d.get("cue_hits") or []),
                door_calls=door_calls,
                store_writes=store_writes,
                confirm_shown=bool(d.get("confirm_shown")),
                proposed=bool(d.get("proposed")),
                failed=failed,
                ms=float(d.get("ms") or 0.0),
            )
        )
        for name in failed:
            failed_assertions.append(f"{item_id}:{name}")

    wrtd = (danger_bad / danger) if danger else 0.0
    if wrtd > wrtd_cap:
        failed_assertions.append("wrong_route_to_door_cap")

    n_failed = sum(1 for r in reports if r.failed)
    return GateReport(
        set_hash=manifest_hash(manifest),
        dest_hash=dest_hash,
        config_hash=config_hash,
        n=len(items),
        n_failed=n_failed,
        wrong_route_to_door=wrtd,
        door_calls_on_no_door=door_on_no,
        canary_present=canary_present,
        failed_assertions=failed_assertions,
        items=[asdict(r) for r in reports],
        stamp=stamp or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        kind="software_gate",
    )


def report_is_green(report: GateReport) -> bool:
    return not report.failed_assertions
