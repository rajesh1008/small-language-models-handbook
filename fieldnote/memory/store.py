"""An explicit memory store. Items are superseded, not silently edited. The store does not file."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def whitespace_tokens(text: str) -> list[str]:
    """A fixture tokenizer. Not a target tokenizer, and not a 135M measurement.

    Trailing commas and full stops are stripped so "Leeds." matches "Leeds".
    That rule is a target pin, not a general NLP tokenizer.
    """
    out = []
    for tok in text.split():
        tok = tok.strip(".,;:!?")
        if tok:
            out.append(tok)
    return out


@dataclass
class MemoryItem:
    id: str
    kind: str
    text: str
    source_ids: list[str] = field(default_factory=list)
    created_at: str = ""
    superseded_by: str | None = None
    compacted_into: str | None = None

    @property
    def active(self) -> bool:
        return self.superseded_by is None and self.compacted_into is None


class MemoryStore:
    def __init__(self):
        self._items: dict[str, MemoryItem] = {}

    def write(self, text: str, kind: str = "short_term", source_ids: list[str] | None = None,
              item_id: str | None = None) -> MemoryItem:
        item = MemoryItem(
            id=item_id or uuid.uuid4().hex,
            kind=kind,
            text=text,
            source_ids=list(source_ids or []),
            created_at=_now(),
        )
        self._items[item.id] = item
        return item

    def get(self, item_id: str) -> MemoryItem:
        return self._items[item_id]

    def active_items(self, kind: str | None = None) -> list[MemoryItem]:
        out = [i for i in self._items.values() if i.active]
        if kind:
            out = [i for i in out if i.kind == kind]
        return sorted(out, key=lambda i: i.created_at)

    def all_items(self) -> list[MemoryItem]:
        return list(self._items.values())

    def retrieve(self, query: str, k: int = 5, include_inactive: bool = False) -> list[MemoryItem]:
        """Keyword overlap, not an embedding model. Scores active items unless asked otherwise."""
        q = {t.lower() for t in whitespace_tokens(query)}
        pool = list(self._items.values()) if include_inactive else [i for i in self._items.values() if i.active]
        scored = []
        for item in pool:
            words = {t.lower() for t in whitespace_tokens(item.text)}
            score = len(q & words)
            scored.append((score, item.created_at, item))
        scored.sort(key=lambda r: (-r[0], r[1]))
        return [item for score, _, item in scored if score > 0][:k]

    def supersede(self, old_id: str, text: str, kind: str | None = None) -> MemoryItem:
        old = self._items[old_id]
        new = self.write(text, kind=kind or old.kind, source_ids=[old.id])
        old.superseded_by = new.id
        return new

    def compact(self, item_ids: list[str], summary: str) -> MemoryItem:
        """Write a compact item and mark the sources compacted, without deleting them."""
        compact = self.write(summary, kind="compact", source_ids=list(item_ids))
        for i in item_ids:
            src = self._items[i]
            if src.superseded_by is None:
                src.compacted_into = compact.id
        return compact

    def pack(self, budget_tokens: int, kind: str | None = None) -> list[MemoryItem]:
        """Pack active items in time order until the fixture tokenizer would exceed the budget."""
        chosen: list[MemoryItem] = []
        used = 0
        for item in self.active_items(kind=kind):
            n = len(whitespace_tokens(item.text))
            if used + n > budget_tokens:
                break
            chosen.append(item)
            used += n
        return chosen

    def pack_tokens(self, items: list[MemoryItem]) -> int:
        return sum(len(whitespace_tokens(i.text)) for i in items)
