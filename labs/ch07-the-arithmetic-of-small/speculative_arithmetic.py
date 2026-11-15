"""Chapter 7: the arithmetic of speculative decoding, checked by simulation.

A small draft model proposes k tokens; the target model verifies them in one pass.
If each draft token is accepted with probability a (independently), the expected number
of tokens produced per target pass is (1 - a^(k+1)) / (1 - a).
"""
import random


def expected_tokens(a, k):
    return (1 - a ** (k + 1)) / (1 - a) if a < 1 else k + 1


def simulate(a, k, passes=200_000, seed=0):
    rng = random.Random(seed)
    produced = 0
    for _ in range(passes):
        n = 0
        while n < k and rng.random() < a:
            n += 1
        produced += n + 1          # accepted drafts plus one token from the target itself
    return produced / passes


def speedup(a, k, draft_cost):
    """Time per target pass = 1 (target) + k * draft_cost (draft passes), in target-pass units."""
    return expected_tokens(a, k) / (1 + k * draft_cost)


print(f"{'accept a':>8} {'k':>3} {'formula':>8} {'simulated':>10} {'speed-up (draft 10% cost)':>27}")
for a in [0.5, 0.7, 0.9]:
    for k in [2, 4, 8]:
        print(f"{a:>8} {k:>3} {expected_tokens(a, k):>8.2f} {simulate(a, k):>10.2f} {speedup(a, k, 0.10):>27.2f}x")
