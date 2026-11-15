"""Chapter 10: how many items does it take to see a 3-point improvement?

Pure Python, no model. Simulate two systems scored on the same n items. System A is right on 90% of items;
system B is right on 93%. They disagree on 8% of items (B alone right on 5.5%, A alone right on 2.5%).
For each n, draw 2,000 evaluation sets and test "B beats A" at one-sided alpha = 0.05 two ways:
  paired:   exact sign test (McNemar) on the items where they disagree
  unpaired: two-proportion z-test, as if the two scores came from different item sets
Power is the share of simulated sets where the test says "B is better".
Deliberate failure: the same numbers with a 40-item set, which is what Chapter 8 used.
"""
import math
import random
import sys

P_A, GAIN, DISAGREE, SIMS, ALPHA = 0.90, 0.03, 0.08, 2000, 0.05
B_ONLY, A_ONLY = (DISAGREE + GAIN) / 2, (DISAGREE - GAIN) / 2


def sign_test_p(b_only: int, a_only: int) -> float:
    """One-sided exact binomial p-value: P(at least b_only wins out of the discordant pairs | p = 0.5)."""
    m = b_only + a_only
    if m == 0:
        return 1.0
    return sum(math.comb(m, k) for k in range(b_only, m + 1)) / 2 ** m


def z_test_p(ka: int, kb: int, n: int) -> float:
    pa, pb, pool = ka / n, kb / n, (ka + kb) / (2 * n)
    se = math.sqrt(2 * pool * (1 - pool) / n) or 1e-9
    return 0.5 * math.erfc(((pb - pa) / se) / math.sqrt(2))


def simulate(n: int, rng: random.Random) -> tuple[float, float, float]:
    paired = unpaired = 0
    observed_gain = []
    for _ in range(SIMS):
        b_only = a_only = both = 0
        for _ in range(n):
            u = rng.random()
            if u < B_ONLY:
                b_only += 1
            elif u < B_ONLY + A_ONLY:
                a_only += 1
            elif u < B_ONLY + A_ONLY + (P_A - A_ONLY):
                both += 1
        ka, kb = both + a_only, both + b_only
        paired += sign_test_p(b_only, a_only) < ALPHA
        unpaired += z_test_p(ka, kb, n) < ALPHA
        observed_gain.append((kb - ka) / n)
    wrong_way = sum(g < 0 for g in observed_gain) / SIMS
    return paired / SIMS, unpaired / SIMS, wrong_way


def best_of(k: int, n: int, p: float, threshold: int, rng: random.Random, sims: int = 20000) -> float:
    hits = 0
    for _ in range(sims):
        best = max(sum(rng.random() < p for _ in range(n)) for _ in range(k))
        hits += best >= threshold
    return hits / sims


if __name__ == "__main__":
    rng = random.Random(10)
    sizes = [int(a) for a in sys.argv[1:]] or [40, 100, 200, 400, 800, 1600]
    print(f"A = {P_A:.2f}, B = {P_A + GAIN:.2f}, disagreement {DISAGREE:.0%}, {SIMS} simulated sets per row\n")
    print(f"{'items':>6}  {'power, paired':>14}  {'power, unpaired':>16}  {'B looks worse':>14}")
    for n in sizes:
        pw, pu, ww = simulate(n, rng)
        print(f"{n:>6}  {pw:>14.2f}  {pu:>16.2f}  {ww:>14.2f}")
    exact = 1 - (1 - sum(math.comb(40, k) * 0.85 ** k * 0.15 ** (40 - k) for k in (39, 40))) ** 20
    print(f"\nbest of 20 variants, all truly 0.85, scoring 39+ of 40: simulated "
          f"{best_of(20, 40, 0.85, 39, rng):.3f}, exact {exact:.3f}")
