"""A final scorecard that can be pending or reader-run, but will not invent a measured cell."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class Cell:
    dest: str
    value: Optional[str]
    kind: str  # measured, pending, reader_run, fixture, not_applicable
    stamp: Optional[str] = None
    note: str = ""

    def __post_init__(self) -> None:
        if self.kind not in {"measured", "pending", "reader_run", "fixture", "not_applicable"}:
            raise ValueError(f"unknown cell kind {self.kind!r}")
        if self.kind == "measured" and (self.value is None or not str(self.value).strip()):
            raise ValueError("a measured cell refuses an empty value")
        if self.kind == "pending" and self.value not in (None, "RESULT-PENDING"):
            raise ValueError("a pending cell refuses a filled value; do not invent a row")
        if self.kind == "reader_run" and self.value not in (None, "", "reader-run"):
            # allow a blank or the label only
            if self.value and not str(self.value).lower().startswith("reader"):
                raise ValueError("a reader-run cell refuses a number presented as ours")

    def to_public(self) -> dict[str, Any]:
        return {
            "dest": self.dest,
            "value": self.value,
            "kind": self.kind,
            "stamp": self.stamp,
            "note": self.note,
        }


@dataclass
class Scorecard:
    title: str
    cells: list[Cell] = field(default_factory=list)

    def add(self, cell: Cell) -> None:
        self.cells.append(cell)

    def pending_count(self) -> int:
        return sum(1 for c in self.cells if c.kind == "pending")

    def to_public(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "cells": [c.to_public() for c in self.cells],
            "pending_count": self.pending_count(),
        }
