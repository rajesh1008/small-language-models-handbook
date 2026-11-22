from __future__ import annotations

import json
import re

ACTION = re.compile(r"(?m)^Action:\s*([A-Za-z][A-Za-z0-9_]*)\s*$")
ARGS_HEAD = re.compile(r"Arguments:\s*")


def _pairs(text: str) -> list[dict]:
    found = []
    for m in ACTION.finditer(text):
        rest = text[m.end():]
        # Arguments should follow this Action, before the next Action if present.
        nxt = ACTION.search(rest)
        window = rest if nxt is None else rest[: nxt.start()]
        ah = ARGS_HEAD.search(window)
        if not ah:
            found.append({"ok": False, "error": "parse_error", "name": m.group(1), "text": text})
            continue
        blob = window[ah.end():].lstrip()
        try:
            payload, _ = json.JSONDecoder().raw_decode(blob)
        except json.JSONDecodeError as e:
            found.append({"ok": False, "error": "bad_json", "detail": str(e), "name": m.group(1), "text": text})
            continue
        if not isinstance(payload, dict):
            found.append({"ok": False, "error": "args_not_object", "name": m.group(1), "text": text})
            continue
        found.append({"ok": True, "name": m.group(1), "args": payload})
    return found


def parse_action(text: str, action_first: bool = False) -> dict:
    """Parse the house format. The last successful Action/Arguments pair wins,
    unless action_first is set, in which case the first pair is used."""
    found = _pairs(text)
    if not found:
        return {"ok": False, "error": "parse_error", "text": text}
    idx = 0 if action_first else -1
    return found[idx]
