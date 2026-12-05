"""In-memory retrieval indexes. TF-IDF is the fixture target; a dense index is a later target."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from fieldnote.rag.chunk import Chunk


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int


def l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return mat / norms


class TfidfIndex:
    """Exact cosine over a TF-IDF matrix. Not an embedding model, not a file store."""

    def __init__(self, chunks: list[Chunk], ngram_range: tuple[int, int] = (1, 2)):
        self.chunks = list(chunks)
        self.vectorizer = TfidfVectorizer(ngram_range=ngram_range, lowercase=True)
        self.matrix = self.vectorizer.fit_transform(c.text for c in self.chunks)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        q = self.vectorizer.transform([query])
        scores = cosine_similarity(q, self.matrix).ravel()
        order = np.argsort(-scores)
        hits = []
        for rank, idx in enumerate(order[:k], 1):
            hits.append(Hit(self.chunks[int(idx)], float(scores[int(idx)]), rank))
        return hits


class DenseIndex:
    """Exact cosine over caller-supplied vectors. The embed target is outside this class."""

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        self.chunks = list(chunks)
        self.vectors = l2_normalize(np.asarray(vectors, dtype=np.float32))

    def search(self, query_vec: np.ndarray, k: int = 5) -> list[Hit]:
        q = l2_normalize(np.asarray(query_vec, dtype=np.float32).reshape(1, -1))
        scores = (self.vectors @ q.T).ravel()
        order = np.argsort(-scores)
        hits = []
        for rank, idx in enumerate(order[:k], 1):
            hits.append(Hit(self.chunks[int(idx)], float(scores[int(idx)]), rank))
        return hits


def rerank_overlap(query: str, hits: list[Hit], k: int | None = None) -> list[Hit]:
    """A cheap lexical rerank: more query tokens in the chunk go first. Target pin."""
    q = {t.lower().strip(".,;:!?") for t in query.split() if t}
    scored = []
    for h in hits:
        words = {t.lower().strip(".,;:!?") for t in h.chunk.text.split() if t}
        scored.append((len(q & words), h.score, h))
    scored.sort(key=lambda r: (-r[0], -r[1]))
    out = []
    for rank, (_, _, h) in enumerate(scored[: k or len(scored)], 1):
        out.append(Hit(h.chunk, h.score, rank))
    return out
