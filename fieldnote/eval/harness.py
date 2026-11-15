"""Fieldnote's evaluation harness (Chapter 10).

An evaluation is: items, a system under test, a scorer, and an honest summary. Every item's output
and score is kept, so results can be re-scored, compared item by item, and bootstrapped.
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable


@dataclass
class Item:
    id: str
    input: str
    truth: dict
    tags: list = field(default_factory=list)


@dataclass
class Result:
    id: str
    output: str
    score: float            # 1.0 / 0.0 for pass-fail tasks, or a graded value
    details: dict
    seconds: float


def run(system: Callable[[Item], str], scorer: Callable[[str, Item], tuple[float, dict]], items: list[Item],
        out: Path | None = None) -> list[Result]:
    results = []
    for it in items:
        t0 = time.perf_counter()
        output = system(it)
        s, details = scorer(output, it)
        results.append(Result(it.id, output, s, details, time.perf_counter() - t0))
    if out:
        out.write_text("\n".join(json.dumps(asdict(r)) for r in results) + "\n")
    return results


def load(path: Path) -> list[Result]:
    return [Result(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]


def mean(xs) -> float:
    return sum(xs) / len(xs)


def bootstrap_ci(scores: list[float], n: int = 10000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap interval for the mean score: resample items with replacement."""
    rng = random.Random(seed)
    k = len(scores)
    means = sorted(mean([scores[rng.randrange(k)] for _ in range(k)]) for _ in range(n))
    return mean(scores), means[int(alpha / 2 * n)], means[int((1 - alpha / 2) * n) - 1]


def paired_bootstrap(a: list[float], b: list[float], n: int = 10000, seed: int = 0):
    """Difference in means (b - a) on the same items, its 95% interval, and the share of resamples
    in which b does not beat a (a one-sided bootstrap p-value)."""
    assert len(a) == len(b)
    rng = random.Random(seed)
    k = len(a)
    diffs = []
    for _ in range(n):
        idx = [rng.randrange(k) for _ in range(k)]
        diffs.append(mean([b[i] - a[i] for i in idx]))
    diffs.sort()
    return mean(b) - mean(a), diffs[int(0.025 * n)], diffs[int(0.975 * n) - 1], sum(d <= 0 for d in diffs) / n


def wilson(k: int, n: int, z: float = 1.96):
    """Wilson score interval for a proportion: better than the normal approximation near 0 or 1."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, centre - half, centre + half


def cohen_kappa(a: list, b: list) -> float:
    labels = set(a) | set(b)
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in labels)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0
