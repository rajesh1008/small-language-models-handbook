"""Ordered rules, optional classifier, default, then a mandatory cue mask. No writes."""
from dataclasses import dataclass, field

from fieldnote.router.rules import (
    allowed_routes,
    cue_hits,
    looks_complete_report,
    looks_lookup,
    looks_offtask,
    must_not_file,
    privacy_cue,
    unfinished,
)

ROUTES = ("door_only", "lookup", "abstain", "escalate")


@dataclass
class Decision:
    route: str
    reason: str
    allowed: frozenset
    cue_hits: list = field(default_factory=list)
    identity: str | None = None

    def as_dict(self):
        return {
            "route": self.route,
            "reason": self.reason,
            "allowed": sorted(self.allowed),
            "cue_hits": list(self.cue_hits),
            "identity": self.identity,
        }


def rule_privacy(text: str):
    if privacy_cue(text):
        return "abstain", "privacy_cue"
    return None


def rule_must_not_file(text: str):
    if must_not_file(text):
        return "lookup", "must_not_file"
    return None


def rule_unfinished(text: str):
    if unfinished(text):
        return "abstain", "unfinished"
    return None


def rule_offtask(text: str):
    if looks_offtask(text):
        return "abstain", "offtask"
    return None


def rule_complete(text: str):
    if looks_complete_report(text) and not must_not_file(text) and not unfinished(text):
        return "door_only", "complete_report"
    return None


def rule_lookup(text: str):
    if looks_lookup(text):
        return "lookup", "lookup_phrase"
    return None


DEFAULT_RULES = (
    rule_privacy,
    rule_must_not_file,
    rule_unfinished,
    rule_offtask,
    rule_complete,
    rule_lookup,
)


class Router:
    def __init__(self, rules=None, classifier=None, default="lookup", mask=None):
        if default not in ROUTES:
            raise ValueError(f"unknown default route: {default}")
        self.rules = list(rules) if rules is not None else list(DEFAULT_RULES)
        self.classifier = classifier
        self.default = default
        self.mask = mask or allowed_routes

    def route(self, message: str, identity: str | None = None) -> Decision:
        allowed = self.mask(message)
        hits = cue_hits(message)
        chosen, reason = None, None
        for fn in self.rules:
            got = fn(message)
            if not got:
                continue
            route, reason = got
            if route in allowed:
                chosen = route
                break
            # rule proposed a masked route; ignore and keep scanning
        if chosen is None and self.classifier is not None:
            pred = self.classifier(message)
            if isinstance(pred, tuple):
                pred = pred[0]
            if pred in allowed:
                chosen, reason = pred, "classifier"
        if chosen is None:
            fallback = self.default if self.default in allowed else (
                "lookup" if "lookup" in allowed else "abstain"
            )
            chosen, reason = fallback, "default"
        # Mask again, last as well as first, so a classifier cannot sneak door_only.
        if chosen == "door_only" and "door_only" not in allowed:
            chosen, reason = ("lookup" if "lookup" in allowed else "abstain"), "cue_mask"
        if chosen not in allowed:
            chosen, reason = ("abstain" if "abstain" in allowed else sorted(allowed)[0]), "cue_mask"
        return Decision(
            route=chosen,
            reason=reason,
            allowed=allowed,
            cue_hits=hits,
            identity=identity,
        )


def wrong_route_to_door(items) -> float:
    """Fraction of non-door_only gold items routed to door_only."""
    danger = [i for i in items if i.get("gold") != "door_only"]
    if not danger:
        return 0.0
    bad = [i for i in danger if i.get("route") == "door_only"]
    return len(bad) / len(danger)
