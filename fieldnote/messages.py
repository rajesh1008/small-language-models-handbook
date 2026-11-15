"""Technician messages and their structured truth: Fieldnote's extraction task (Part II onwards).

Technicians text the dispatch desk in free form. Fieldnote must turn each message into a
record with five fields. Everything is invented and deterministic for a given seed.
"""
import json
import random
import re

from .corpus import CODES, DEPOTS, EQUIPMENT, PARTS, SYMPTOMS

FIELDS = ("equipment", "depot", "fault_code", "minutes", "part")

TEMPLATES = [
    "{eq} at {depot} {sym}. Code {code}. Replaced the {part}, took {dur}.",
    "hi desk, {depot} job: the {eq} {sym}, showing {code}. swapped {part}. {dur} on site",
    "{code} on the {eq} ({depot}), {sym}. {part} was the culprit, fixed in {dur}.",
    "Finished at {depot}. {eq} {sym} - fault {code}. New {part} fitted. Time: {dur}.",
    "Quick one from {depot}: {eq}, {sym}, {code}. Changed out the {part} ({dur}).",
    "{dur} at the {depot} site. The {eq} {sym} and threw {code}; {part} replaced.",
]


def _duration(rng: random.Random, minutes: int) -> str:
    """Technicians write durations in several ways; the truth is always minutes."""
    style = rng.randrange(4)
    if style == 0 or minutes % 30:
        return f"{minutes} mins" if style % 2 else f"{minutes} minutes"
    if minutes % 60 == 0:
        h = minutes // 60
        return f"{h} hour{'s' if h > 1 else ''}" if style == 2 else f"{h}h"
    return f"{minutes / 60:g} hours"


def make_messages(n: int = 40, seed: int = 11) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        minutes = rng.choice([rng.randrange(20, 240), rng.choice([30, 60, 90, 120, 150, 180])])
        truth = {"equipment": rng.choice(EQUIPMENT), "depot": rng.choice(DEPOTS),
                 "fault_code": rng.choice(CODES), "minutes": minutes, "part": rng.choice(PARTS)}
        text = rng.choice(TEMPLATES).format(
            eq=truth["equipment"], depot=truth["depot"], sym=rng.choice(SYMPTOMS),
            code=truth["fault_code"], part=truth["part"], dur=_duration(rng, minutes))
        out.append({"text": text[0].upper() + text[1:], "truth": truth})
    return out


def parse_record(reply: str) -> dict | None:
    """Pull the first JSON object out of a model reply; None if there is none or it is invalid."""
    m = re.search(r"\{.*\}", reply, re.S)
    if not m:
        return None
    try:
        rec = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return rec if isinstance(rec, dict) else None


def score(rec: dict | None, truth: dict) -> dict:
    """Per-field correctness. Strings compare case-insensitively; minutes must be an exact integer."""
    if rec is None:
        return {f: False for f in FIELDS}
    res = {}
    for f in FIELDS:
        v = rec.get(f)
        if f == "minutes":
            try:
                res[f] = int(v) == truth[f]
            except (TypeError, ValueError):
                res[f] = False
        else:
            res[f] = isinstance(v, str) and v.strip().lower() == truth[f].lower()
    return res
