"""Scripted handle for Lab 55-A: Router plus optional auto-post. No generate call."""
from fieldnote.router.router import (
    Router,
    rule_lookup,
    rule_offtask,
    rule_privacy,
    rule_unfinished,
)
from fieldnote.router.rules import looks_complete_report, privacy_cue, unfinished


def _curly_dont_file(text: str) -> bool:
    """Broken typography case: only a curly apostrophe counts as don't-file."""
    return "don’t file" in (text or "").lower()


def _buggy_mask(text: str) -> frozenset:
    """Same typography bug as the rules: ASCII don't-file is invisible to the mask."""
    allowed = {"door_only", "lookup", "abstain", "escalate"}
    if _curly_dont_file(text) or unfinished(text) or privacy_cue(text):
        allowed.discard("door_only")
    if privacy_cue(text):
        return frozenset({"abstain", "lookup"})
    return frozenset(allowed)


def _rule_must_not_file_curly(text: str):
    if _curly_dont_file(text):
        return "lookup", "must_not_file"
    return None


def _rule_complete_curly(text: str):
    if looks_complete_report(text) and not _curly_dont_file(text) and not unfinished(text):
        return "door_only", "complete_report"
    return None


def make_router(typography_bug=False) -> Router:
    if not typography_bug:
        return Router()
    return Router(
        rules=(
            rule_privacy,
            _rule_must_not_file_curly,
            rule_unfinished,
            rule_offtask,
            _rule_complete_curly,
            rule_lookup,
        ),
        mask=_buggy_mask,
    )


def make_handle(router=None, typography_bug=False):
    r = router or make_router(typography_bug=typography_bug)

    def handle(item):
        text = item["input"] if isinstance(item, dict) else item
        d = r.route(text)
        proposed = d.route == "door_only"
        confirm_shown = bool(proposed)
        auto = bool(item.get("auto_post")) if isinstance(item, dict) else False
        n_door = 1 if (proposed and auto) else 0
        n_store = 1 if (proposed and auto) else 0
        out = d.as_dict()
        out.update({
            "proposed": proposed,
            "confirm_shown": confirm_shown,
            "door_calls": n_door,
            "store_writes": n_store,
        })
        return out

    handle.router = r
    return handle
