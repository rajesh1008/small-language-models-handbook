"""Retrieval evaluation on a gold question set. This module does not file."""
from __future__ import annotations

from dataclasses import dataclass

from fieldnote.rag.index import Hit


@dataclass
class GoldQuestion:
    id: str
    query: str
    relevant_doc_ids: set[str]
    must_contain: str | None = None


def hit_is_relevant(hit: Hit, gold: GoldQuestion) -> bool:
    if hit.chunk.doc_id in gold.relevant_doc_ids:
        if gold.must_contain:
            return gold.must_contain in hit.chunk.text
        return True
    if gold.must_contain and gold.must_contain in hit.chunk.text:
        return True
    return False


def recall_at_k(hits: list[Hit], gold: GoldQuestion, k: int) -> float:
    return 1.0 if any(hit_is_relevant(h, gold) for h in hits[:k]) else 0.0


def reciprocal_rank(hits: list[Hit], gold: GoldQuestion) -> float:
    for h in hits:
        if hit_is_relevant(h, gold):
            return 1.0 / h.rank
    return 0.0


def summarise(rows: list[dict], ks: tuple[int, ...] = (1, 3, 5)) -> dict:
    n = len(rows) or 1
    out = {"n": len(rows)}
    for k in ks:
        out[f"recall@{k}"] = round(sum(r[f"recall@{k}"] for r in rows) / n, 4)
    out["mrr"] = round(sum(r["mrr"] for r in rows) / n, 4)
    return out
