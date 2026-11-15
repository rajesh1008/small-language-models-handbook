"""Exact and near-duplicate detection with MinHash and LSH, from scratch (Chapter 13).

MinHash estimates the Jaccard similarity of two documents' shingle sets from short signatures;
locality-sensitive hashing (LSH) groups signatures into bands so that only likely pairs are compared.
"""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict

import numpy as np

PRIME = (1 << 31) - 1          # Mersenne prime; a * x stays below 2**62, so uint64 arithmetic is exact
_WORD = re.compile(r"\w+")


def exact_key(text: str) -> str:
    return hashlib.sha1(" ".join(_WORD.findall(text.lower())).encode()).hexdigest()


def shingles(text: str, n: int = 5) -> set[int]:
    """Hashed word n-grams of the lower-cased text, as 31-bit integers."""
    w = _WORD.findall(text.lower())
    grams = [" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))]
    return {int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "little") % PRIME for g in grams}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


class MinHasher:
    def __init__(self, num_perm: int = 128, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, PRIME, num_perm, dtype=np.uint64)
        self.b = rng.integers(0, PRIME, num_perm, dtype=np.uint64)
        self.num_perm = num_perm

    def signature(self, sh: set[int]) -> np.ndarray:
        """The minimum of each of num_perm random hash functions over the shingle set."""
        x = np.fromiter(sh, dtype=np.uint64, count=len(sh))[:, None]
        return ((x * self.a + self.b) % PRIME).min(axis=0)


def estimate(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    return float((sig_a == sig_b).mean())


def candidate_probability(s: float, bands: int, rows: int) -> float:
    """Chance that two documents with Jaccard similarity s share at least one band: 1 - (1 - s^r)^b."""
    return 1 - (1 - s ** rows) ** bands


class LSHIndex:
    def __init__(self, bands: int = 32, rows: int = 4):
        self.bands, self.rows = bands, rows
        self.buckets: list[dict] = [defaultdict(list) for _ in range(bands)]

    def add(self, key, sig: np.ndarray) -> set:
        """Insert a signature and return the keys already in any shared bucket."""
        found = set()
        for i in range(self.bands):
            band = sig[i * self.rows:(i + 1) * self.rows].tobytes()
            found.update(self.buckets[i][band])
            self.buckets[i][band].append(key)
        return found


def near_duplicate_clusters(texts: dict, threshold: float = 0.7, num_perm: int = 128,
                            bands: int = 32, rows: int = 4, n: int = 5):
    """Cluster documents whose estimated Jaccard similarity is at least `threshold`.

    Returns (clusters, stats): clusters maps each key to its cluster's representative (the first seen).
    """
    assert bands * rows == num_perm
    mh, idx = MinHasher(num_perm), LSHIndex(bands, rows)
    sigs, parent = {}, {}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    candidates = confirmed = 0
    for key, text in texts.items():
        sigs[key] = mh.signature(shingles(text, n))
        parent[key] = key
        for other in idx.add(key, sigs[key]):
            candidates += 1
            if estimate(sigs[key], sigs[other]) >= threshold:
                confirmed += 1
                ra, rb = find(key), find(other)
                if ra != rb:
                    parent[ra] = rb
    clusters = {k: find(k) for k in texts}
    return clusters, {"candidates": candidates, "confirmed": confirmed,
                      "clusters": len(set(clusters.values())), "docs": len(texts)}


def ngram_overlap(doc: str, index: set, n: int = 13) -> int:
    """How many of the document's word n-grams appear in an index built from evaluation items."""
    w = _WORD.findall(doc.lower())
    return sum(" ".join(w[i:i + n]) in index for i in range(len(w) - n + 1))


def ngram_index(texts, n: int = 13) -> set:
    out = set()
    for t in texts:
        w = _WORD.findall(t.lower())
        out.update(" ".join(w[i:i + n]) for i in range(len(w) - n + 1))
    return out
