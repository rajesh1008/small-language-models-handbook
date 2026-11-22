"""Conservative sequence checks. Not a designer, not experimental validation."""

from __future__ import annotations

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")


def is_legal_sequence(text: str, min_len: int = 10, max_len: int = 200) -> tuple[bool, str]:
    seq = "".join(text.split()).upper()
    if not seq:
        return False, "empty"
    if any(ch not in STANDARD_AA for ch in seq):
        return False, "illegal_alphabet"
    if len(seq) < min_len:
        return False, "too_short"
    if len(seq) > max_len:
        return False, "too_long"
    return True, "ok"


def hydrophobic_fraction(seq: str) -> float:
    hydro = set("AILMFWV")
    s = "".join(seq.split()).upper()
    if not s:
        return 0.0
    return sum(ch in hydro for ch in s) / len(s)


def composition_flag(seq: str, max_hydrophobic: float = 0.8) -> tuple[bool, str]:
    """True means the conservative filter flagged the string. A pass is not a property."""
    legal, reason = is_legal_sequence(seq)
    if not legal:
        return True, reason
    frac = hydrophobic_fraction(seq)
    if frac >= max_hydrophobic:
        return True, "hydrophobic_fraction"
    return False, "ok"
