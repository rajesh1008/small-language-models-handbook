#!/usr/bin/env python3
"""Reference-counted blocks and copy-on-write for Chapter 44 Lab 44-B.

Still a slot toy, not a target timing. Each block holds a list of B integer
markers so a test can see a crossed write.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Block:
    id: int
    slots: list[int]
    refcount: int = 0


class CowPool:
    def __init__(self, n_blocks: int, block_size: int):
        self.block_size = block_size
        self.blocks = [Block(i, [0] * block_size, 0) for i in range(n_blocks)]
        self.free = list(range(n_blocks))

    def alloc(self) -> int:
        if not self.free:
            raise MemoryError("pool empty")
        i = self.free.pop(0)
        self.blocks[i].refcount = 1
        self.blocks[i].slots = [0] * self.block_size
        return i

    def retain(self, i: int) -> None:
        self.blocks[i].refcount += 1

    def release(self, i: int) -> None:
        b = self.blocks[i]
        b.refcount -= 1
        if b.refcount < 0:
            raise RuntimeError(f"block {i} underflow")
        if b.refcount == 0:
            self.free.append(i)

    def cow(self, i: int) -> int:
        """Return i if it is private, otherwise a copy that the caller uniquely owns."""
        b = self.blocks[i]
        if b.refcount == 1:
            return i
        j = self.alloc()
        self.blocks[j].slots = list(b.slots)
        # alloc() already set refcount 1 on j; drop our share of i
        self.release(i)
        return j


@dataclass
class Seq:
    blocks: list[int] = field(default_factory=list)
    tokens: int = 0

    def share_from(self, other: "Seq", pool: CowPool) -> None:
        self.blocks = list(other.blocks)
        self.tokens = other.tokens
        for i in self.blocks:
            pool.retain(i)

    def write(self, marker: int, pool: CowPool) -> None:
        B = pool.block_size
        if self.tokens % B == 0:
            self.blocks.append(pool.alloc())
        else:
            last = self.blocks[-1]
            fresh = pool.cow(last)
            self.blocks[-1] = fresh
        pos = self.tokens % B
        pool.blocks[self.blocks[-1]].slots[pos] = marker
        self.tokens += 1


def shared_stem(pool: CowPool, stem_tokens: int, stem_marker: int) -> Seq:
    s = Seq()
    for k in range(stem_tokens):
        s.write(stem_marker, pool)
    return s
