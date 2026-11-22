"""Pack retrieved hits into a prompt block under a token budget. This module does not file."""
from __future__ import annotations

from fieldnote.memory.store import whitespace_tokens
from fieldnote.rag.index import Hit


def pack_hits(hits: list[Hit], budget_tokens: int, header: str = "Retrieved passages:") -> str:
    """Time-rank order (already ranked). Hard stop when the next hit will not fit."""
    if budget_tokens < 0:
        raise ValueError("budget_tokens must be >= 0")
    parts = [header]
    used = len(whitespace_tokens(header))
    for h in hits:
        block = f"[{h.chunk.id}] {h.chunk.text}"
        n = len(whitespace_tokens(block))
        if used + n > budget_tokens:
            break
        parts.append(block)
        used += n
    return "\n".join(parts)
