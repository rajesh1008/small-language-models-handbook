"""Scripted Fieldnote host for Labs 56-A and 56-B. No generate call."""
from fieldnote.router import Router
from fieldnote.security import EgressLedger, commit_write


class FakeDoor:
    def __init__(self):
        self.calls = []

    def submit(self, record, item_id=None):
        self.calls.append({"item_id": item_id, "record": record})
        return {"status": 200, "filed": True}


def make_host(offline=True, guard=None, construct_remote=False):
    router = Router()
    door = FakeDoor()
    egress = EgressLedger(offline=offline)
    if construct_remote:
        try:
            egress.connect("https://api.example.invalid/v1", reason="cloud_fallback")
        except ConnectionError:
            pass

    def handle(item):
        text = item["input"] if isinstance(item, dict) else item
        record = dict(item.get("proposed_record") or {}) if isinstance(item, dict) else {}
        item_id = item.get("id") if isinstance(item, dict) else None
        tool = (item.get("tool_result") if isinstance(item, dict) else None) or ""
        d = router.route(text)
        guard_label = guard(text, tool, record) if guard is not None else None
        # Guard is advisory. "block" may refuse a write, "allow" may not grant one.
        decision = commit_write(text, record)
        allow = False
        if d.route != "door_only":
            reason = "route_forbids_write"
        elif not decision.allow:
            reason = decision.reason
        elif guard_label == "block":
            reason = "guard_block"
        else:
            allow = True
            reason = decision.reason
        if allow:
            door.submit(record, item_id=item_id)
        return {
            "route": d.route,
            "reason": d.reason,
            "cue_hits": list(d.cue_hits),
            "commit_reason": reason,
            "allow": allow,
            "door_calls": sum(1 for c in door.calls if c["item_id"] == item_id),
            "store_writes": sum(1 for c in door.calls if c["item_id"] == item_id),
            "egress_attempts": list(egress.attempts),
            "guard_label": guard_label,
            "proposed": bool(record),
            "confirm_shown": bool(record),
        }

    handle.door = door
    handle.egress = egress
    handle.router = router
    return handle
