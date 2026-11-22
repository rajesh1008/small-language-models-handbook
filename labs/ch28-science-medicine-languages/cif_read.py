"""A tiny CIF-like field reader. The parser, not a model, is the source of truth."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Cell:
    a: float | None = None
    b: float | None = None
    c: float | None = None


_CELL_RE = {
    "a": re.compile(r"_cell_length_a\s+([0-9.]+)"),
    "b": re.compile(r"_cell_length_b\s+([0-9.]+)"),
    "c": re.compile(r"_cell_length_c\s+([0-9.]+)"),
}


def parse_cell(text: str) -> Cell:
    vals = {}
    for name, pat in _CELL_RE.items():
        m = pat.search(text)
        vals[name] = float(m.group(1)) if m else None
    return Cell(**vals)


def atoms_started(text: str) -> bool:
    return "loop_" in text and "_atom_site" in text
