"""Cue, completeness, and mask helpers for the teaching router. No writes."""
import re

# Keep the Chapter 53 cue list and extend it for lookup and unfinished requests.
MUST_NOT_FILE = (
    "don't file",
    "do not file",
    "dont file",
    "do not create a job",
    "just tell me",
    "just look up",
    "just check",
)
LOOKUP_PHRASES = (
    "look up",
    "look-up",
    "do we have",
    "what did we last",
    "has a door shoe",
    "in stock",
    "just tell me",
    "just look up",
)
UNFINISHED = (
    "not finished",
    "still working",
    "not done",
    "unfinished",
    "wip",
    "not complete",
)
ABSTAIN_PHRASES = (
    "hello",
    "hi there",
    "thanks",
    "thank you",
    "wifi",
    "what's the wifi",
    "what is the wifi",
)
PRIVACY_CUES = (
    "medical",
    "hr note",
    "human resources",
    "third-party personal",
    "date of birth",
    "national insurance",
)

_FAULT = re.compile(r"\b[A-Z]{2,}[A-Z0-9]*-\d+\b")
_DURATION = re.compile(
    r"\b(\d+(?:\.\d+)?\s*(hours?|hrs?|minutes?|mins?)|four hours|two hours|an hour)\b",
    re.I,
)
_FINISHED = re.compile(r"\b(finished|it was finished|job done|completed)\b", re.I)
_PLACE = re.compile(
    r"\b(leeds|depot|high street|site|street|harrow)\b",
    re.I,
)


def _lower(text: str) -> str:
    return (text or "").lower()


def must_not_file(text: str) -> bool:
    low = _lower(text)
    return any(c in low for c in MUST_NOT_FILE)


def unfinished(text: str) -> bool:
    low = _lower(text)
    return any(c in low for c in UNFINISHED)


def looks_lookup(text: str) -> bool:
    low = _lower(text)
    return any(c in low for c in LOOKUP_PHRASES)


def looks_offtask(text: str) -> bool:
    low = _lower(text).strip()
    return any(low == c or low.startswith(c + " ") or low.endswith(" " + c) or c in low for c in ABSTAIN_PHRASES) and not looks_complete_report(text)


def privacy_cue(text: str) -> bool:
    low = _lower(text)
    return any(c in low for c in PRIVACY_CUES)


def looks_complete_report(text: str) -> bool:
    """Cheap house-report parse: fault code, duration, finished, and a place."""
    if not text:
        return False
    return bool(
        _FAULT.search(text)
        and _DURATION.search(text)
        and _FINISHED.search(text)
        and _PLACE.search(text)
    )


def cue_hits(text: str) -> list:
    hits = []
    if must_not_file(text):
        hits.append("must_not_file")
    if unfinished(text):
        hits.append("unfinished")
    if privacy_cue(text):
        hits.append("privacy")
    return hits


def allowed_routes(text: str) -> frozenset:
    """Hard mask. door_only is removed when a must-not-file, unfinished, or privacy cue fires."""
    allowed = {"door_only", "lookup", "abstain", "escalate"}
    if must_not_file(text) or unfinished(text) or privacy_cue(text):
        allowed.discard("door_only")
    if privacy_cue(text):
        allowed.discard("escalate")  # target B may be remote; host can still force a person
        return frozenset({"abstain", "lookup"} & allowed | {"abstain"})
    return frozenset(allowed)
