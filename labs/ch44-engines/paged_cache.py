#!/usr/bin/env python3
"""A tiny block allocator that shows why PagedAttention exists (Chapter 44).

This is not vLLM, not a kernel, and not a target timing. It counts *slots*, not
bytes of a real KV cache. Each slot stands for one token's worth of K and V.
The 135M 16-bit floor, 23,040 bytes/token, can be applied afterwards as arithmetic.

    python3 paged_cache.py --seqs 4 --prefills 128,64,32,16 --decode 40 --block 16 --max-len 2048
"""
from __future__ import annotations

import argparse, json
from dataclasses import dataclass, field


BYTES_PER_TOKEN_F16 = 23_040  # Chapter 38/42 floor for SmolLM2-135M at 16-bit


@dataclass
class Sequence:
    seq_id: int
    tokens: int
    blocks: list[int] = field(default_factory=list)

    def block_slots(self, block_size: int) -> int:
        return len(self.blocks) * block_size


class BlockPool:
    def __init__(self, n_blocks: int, block_size: int):
        self.block_size = block_size
        self.free = list(range(n_blocks))
        self.n_blocks = n_blocks

    def alloc(self, n: int) -> list[int]:
        if n > len(self.free):
            raise MemoryError(f"need {n} blocks, {len(self.free)} free of {self.n_blocks}")
        out = self.free[:n]
        self.free = self.free[n:]
        return out

    def free_blocks(self, ids: list[int]) -> None:
        self.free.extend(ids)


def blocks_needed(tokens: int, block_size: int) -> int:
    return (tokens + block_size - 1) // block_size if tokens else 0


def reserved_contiguous(n_seqs: int, max_len: int) -> int:
    """The naive reservation: every sequence owns max_len slots, used or not."""
    return n_seqs * max_len


def simulate(prefills: list[int], n_decode: int, block_size: int, max_len: int, extra_blocks: int = 8):
    """Prefill each sequence, then decode n_decode tokens on all of them, one step at a time."""
    # Worst-case blocks if every sequence ran to max_len, plus a small slack for the toy.
    need = sum(blocks_needed(max_len, block_size) for _ in prefills) + extra_blocks
    pool = BlockPool(need, block_size)
    seqs = []
    for i, p in enumerate(prefills):
        s = Sequence(i, 0)
        s.blocks = pool.alloc(blocks_needed(p, block_size))
        s.tokens = p
        seqs.append(s)
    for _ in range(n_decode):
        for s in seqs:
            used_in_last = s.tokens % block_size
            if used_in_last == 0:
                s.blocks.extend(pool.alloc(1))
            s.tokens += 1
    paged_slots = sum(s.block_slots(block_size) for s in seqs)
    used_tokens = sum(s.tokens for s in seqs)
    reserved = reserved_contiguous(len(seqs), max_len)
    waste_paged = paged_slots - used_tokens
    waste_contig = reserved - used_tokens
    return {
        "block_size": block_size,
        "max_len": max_len,
        "n_seqs": len(seqs),
        "prefills": prefills,
        "n_decode": n_decode,
        "used_tokens": used_tokens,
        "paged_slots": paged_slots,
        "contiguous_slots": reserved,
        "waste_paged_slots": waste_paged,
        "waste_contiguous_slots": waste_contig,
        "slot_ratio_paged_over_contig": round(paged_slots / reserved, 4) if reserved else None,
        "bytes_used_if_135m_f16": used_tokens * BYTES_PER_TOKEN_F16,
        "bytes_paged_if_135m_f16": paged_slots * BYTES_PER_TOKEN_F16,
        "bytes_contig_if_135m_f16": reserved * BYTES_PER_TOKEN_F16,
        "blocks_per_seq": [len(s.blocks) for s in seqs],
        "free_blocks_left": len(pool.free),
        "label": "slot arithmetic and a toy allocator, not a vLLM target timing",
    }


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--prefills", default="128,64,32,16")
    p.add_argument("--decode", type=int, default=40)
    p.add_argument("--block", type=int, default=16)
    p.add_argument("--max-len", type=int, default=2048)
    args = p.parse_args(argv)
    prefills = [int(x) for x in args.prefills.split(",") if x.strip()]
    out = simulate(prefills, args.decode, args.block, args.max_len)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
