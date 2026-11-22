#!/usr/bin/env python3
"""A tiny semantic cache, to show why token-identical reuse is safer (Chapter 45).

Vectors are supplied by the caller (so this box does not start an embedding
model beside the Part IV queue). The cache returns a stored record when cosine
similarity to a previous prompt meets a threshold. Lab 45-B plants two Fieldnote
tickets that are close in words and *must not* share a filed record, because the
minutes differ.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("dimension mismatch")
    dot = sum(x*y for x, y in zip(a, b))
    na = math.sqrt(sum(x*x for x in a))
    nb = math.sqrt(sum(y*y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


@dataclass
class Entry:
    prompt: str
    vector: list[float]
    record: dict


@dataclass
class SemanticCache:
    threshold: float
    items: list[Entry] = field(default_factory=list)
    hits: int = 0
    misses: int = 0
    false_hits: int = 0  # filled by a lab when a hit disagrees with a gold record

    def lookup(self, prompt: str, vector: list[float]) -> dict | None:
        best, best_s = None, -1.0
        for e in self.items:
            s = cosine(vector, e.vector)
            if s > best_s:
                best, best_s = e, s
        if best is not None and best_s >= self.threshold:
            self.hits += 1
            return {"record": best.record, "score": best_s, "prompt": best.prompt}
        self.misses += 1
        return None

    def store(self, prompt: str, vector: list[float], record: dict) -> None:
        self.items.append(Entry(prompt, vector, record))
