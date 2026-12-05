#!/usr/bin/env python3
"""Lab 50-B: TF-IDF retrieve and a lexical rerank on the Fieldnote fixture corpus."""
from __future__ import annotations

import json, inspect, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fieldnote.rag import index as index_mod
from fieldnote.rag.chunk import char_chunks
from fieldnote.rag.corpus import DOCS, QUESTIONS
from fieldnote.rag.evaluate import GoldQuestion, recall_at_k, reciprocal_rank, summarise
from fieldnote.rag.index import TfidfIndex, rerank_overlap


def build_chunks(size: int, overlap: int):
    chunks = []
    for doc_id, text in DOCS.items():
        chunks.extend(char_chunks(text, size=size, overlap=overlap, doc_id=doc_id))
    return chunks


def eval_index(index, questions, k=5, rerank=False):
    rows = []
    for q in questions:
        gold = GoldQuestion(q["id"], q["query"], set(q["relevant"]), q.get("must_contain"))
        hits = index.search(q["query"], k=max(k, 8))
        if rerank:
            hits = rerank_overlap(q["query"], hits, k=k)
        else:
            hits = hits[:k]
        rows.append({
            "id": q["id"],
            "recall@1": recall_at_k(hits, gold, 1),
            "recall@3": recall_at_k(hits, gold, 3),
            "recall@5": recall_at_k(hits, gold, 5),
            "mrr": reciprocal_rank(hits, gold),
            "top": [{"id": h.chunk.id, "score": round(h.score, 4), "text": h.chunk.text[:80]} for h in hits[:3]],
        })
    return rows, summarise(rows)


def main() -> dict:
    src = inspect.getsource(index_mod)
    assert "v1/extract" not in src and "DoorClient" not in src and "handle_extract" not in src

    # Two chunk targets: a mid-sized window, and a smaller window with overlap.
    a_chunks = build_chunks(size=160, overlap=0)
    b_chunks = build_chunks(size=80, overlap=20)
    a = TfidfIndex(a_chunks)
    b = TfidfIndex(b_chunks)
    rows_a, sum_a = eval_index(a, QUESTIONS)
    rows_b, sum_b = eval_index(b, QUESTIONS)
    rows_r, sum_r = eval_index(b, QUESTIONS, rerank=True)

    result = {
        "passed": True,
        "store_has_no_door_client": True,
        "n_docs": len(DOCS),
        "n_questions": len(QUESTIONS),
        "dest_160_0": {"n_chunks": len(a_chunks), **sum_a},
        "dest_80_20": {"n_chunks": len(b_chunks), **sum_b},
        "dest_80_20_rerank": {"n_chunks": len(b_chunks), **sum_r},
        "rows_160_0": rows_a,
        "rows_80_20": rows_b,
        "rows_80_20_rerank": rows_r,
        "label": "TF-IDF fixture corpus, not a neural embedding model",
    }
    Path(__file__).with_name("results-50b-tfidf.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "passed": True,
        "dest_160_0": result["dest_160_0"],
        "dest_80_20": result["dest_80_20"],
        "dest_80_20_rerank": result["dest_80_20_rerank"],
    }, indent=2))
    return result


if __name__ == "__main__":
    main()
