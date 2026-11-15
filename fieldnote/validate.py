"""Check that a line is a well-formed Harrow maintenance note (Chapter 5 and later)."""
import re

from .corpus import ACTIONS, CODES, DEPOTS, EQUIPMENT, NAMES, PARTS, SYMPTOMS

_alt = lambda xs: "|".join(re.escape(x) for x in xs)  # noqa: E731
_actions = _alt([a.format(p="{P}") for a in ACTIONS]).replace(r"\{P\}", f"(?:{_alt(PARTS)})")
NOTE_RE = re.compile(
    rf"Work order \d{{5}} \((?:{_alt(DEPOTS)})\)\. The (?:{_alt(EQUIPMENT)}) (?:{_alt(SYMPTOMS)})\. "
    rf"Fault code (?:{_alt(CODES)})\. (?:{_alt(NAMES)}) (?:{_actions}) in \d{{2,3}} minutes\. "
    r"(?:Unit returned to service\.|Follow-up visit booked\.|Awaiting parts\.|Customer advised to monitor\.)$"
)


def is_valid_note(line: str) -> bool:
    return bool(NOTE_RE.match(line.strip()))
