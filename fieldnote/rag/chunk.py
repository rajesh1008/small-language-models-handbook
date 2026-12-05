"""Chunking helpers. A boundary can hide a fault code; overlap is a target pin."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    text: str
    start: int
    end: int


def char_chunks(text: str, size: int, overlap: int, doc_id: str = "doc") -> list[Chunk]:
    """Fixed-size character windows. overlap must be < size."""
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError(f"need size > overlap >= 0, got size={size} overlap={overlap}")
    out: list[Chunk] = []
    i, n = 0, 0
    while i < len(text):
        j = min(len(text), i + size)
        out.append(Chunk(id=f"{doc_id}:{n}", doc_id=doc_id, text=text[i:j], start=i, end=j))
        n += 1
        if j == len(text):
            break
        i += size - overlap
    return out


def token_chunks(tokens: list[str], size: int, overlap: int, doc_id: str = "doc") -> list[Chunk]:
    """Fixed-size token windows, joined with spaces. Tokens are caller-defined."""
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError(f"need size > overlap >= 0, got size={size} overlap={overlap}")
    out: list[Chunk] = []
    i, n = 0, 0
    while i < len(tokens):
        j = min(len(tokens), i + size)
        text = " ".join(tokens[i:j])
        out.append(Chunk(id=f"{doc_id}:{n}", doc_id=doc_id, text=text, start=i, end=j))
        n += 1
        if j == len(tokens):
            break
        i += size - overlap
    return out


def holds(chunk: Chunk, needle: str) -> bool:
    return needle in chunk.text
