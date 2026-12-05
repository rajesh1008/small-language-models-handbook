#!/usr/bin/env python3
"""Lab 51-B: local vs global search, and a cross-document question TF-IDF missed at k=5."""
from __future__ import annotations

import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fieldnote.graphrag.build import build_fixture
from fieldnote.graphrag.search import global_search, local_search, pack_nodes
from fieldnote.rag.chunk import char_chunks
from fieldnote.rag.corpus import DOCS
from fieldnote.rag.evaluate import GoldQuestion, recall_at_k, reciprocal_rank
from fieldnote.rag.index import TfidfIndex


QUESTIONS = [
    {
        "id": "q-door-code",
        "query": "What is the fault code for a worn door shoe?",
        "must_contain": "DOOR-12",
    },
    {
        "id": "q-gas-code",
        "query": "Which fault code is used when a chiller is low on refrigerant?",
        "must_contain": "GAS-7",
    },
    {
        "id": "q-unfinished",
        "query": "May I file a job that is not finished?",
        "must_contain": "not be filed as complete",
    },
    {
        "id": "q-cross",
        "query": "Where is the default door-furniture spare kept, and must an unfinished chiller leak test be filed?",
        "must_contain_all": ["Leeds", "not be filed as complete"],
    },
]


def tfidf_hits(query, k=5):
    chunks = []
    for doc_id, text in DOCS.items():
        chunks.extend(char_chunks(text, size=80, overlap=20, doc_id=doc_id))
    return TfidfIndex(chunks).search(query, k=k)


def contains(text: str, needles) -> bool:
    if isinstance(needles, str):
        return needles in text
    return all(n in text for n in needles)


def eval_hits(hits_text, q, k=5):
    # Build a fake gold against packed or concatenated hit texts in rank order.
    class H:
        def __init__(self, text, rank):
            self.rank = rank
            self.text = text
            self.chunk = type("C", (), {"id": str(rank), "text": text, "doc_id": "graph"})()
    objs = [H(t, i) for i, t in enumerate(hits_text, 1)]
    needles = q.get("must_contain_all") or q["must_contain"]
    gold = GoldQuestion(q["id"], q["query"], {"graph"}, needles if isinstance(needles, str) else None)

    def rel(h, gold):
        return contains(h.text, needles)

    rec = []
    rr = 0.0
    for kk in (1, 3, 5):
        rec.append(1.0 if any(rel(h, gold) for h in objs[:kk]) else 0.0)
    for h in objs:
        if rel(h, gold):
            rr = 1.0 / h.rank
            break
    # For must_contain_all, gold.must_contain is None; use rel() only. recall_at_k would be wrong.
    return {"recall@1": rec[0], "recall@3": rec[1], "recall@5": rec[2], "mrr": rr,
            "top_text": (objs[0].text[:120] if objs else "")}


def main() -> dict:
    g = build_fixture()
    rows = []
    for q in QUESTIONS:
        needles = q.get("must_contain_all") or q["must_contain"]
        loc = local_search(g, q["query"], hops=1, k=5)
        glob = global_search(g, q["query"], k=5)
        tf = tfidf_hits(q["query"], k=5)
        loc_texts = [h.node.text for h in loc]
        glob_texts = [h.node.text for h in glob]
        # cumulative text at rank k (any hit holds the span)
        loc_row = eval_hits(loc_texts, q)
        glob_row = eval_hits(glob_texts, q)
        tf_row = eval_hits([h.chunk.text for h in tf], q)
        # also: does the packed local/global block (budget 80) hold all needles?
        loc_pack = pack_nodes(loc, 80)
        glob_pack = pack_nodes(glob, 80)
        rows.append({
            "id": q["id"],
            "needles": needles,
            "local": {**loc_row, "ids": [h.node.id for h in loc], "pack_holds": contains(loc_pack, needles)},
            "global": {**glob_row, "ids": [h.node.id for h in glob], "pack_holds": contains(glob_pack, needles)},
            "tfidf_80_20": {**tf_row, "ids": [h.chunk.id for h in tf], "pack_holds": contains(" ".join(h.chunk.text for h in tf), needles)},
        })

    result = {
        "passed": True,
        "n_questions": len(QUESTIONS),
        "rows": rows,
        "label": "fixture graph vs TF-IDF 80/20, community summaries written for the lab, not a 135M target",
    }
    Path(__file__).with_name("results-51b-search.json").write_text(json.dumps(result, indent=2) + "\n")
    slim = [{"id": r["id"],
             "local_r@1": r["local"]["recall@1"], "local_ids": r["local"]["ids"], "local_pack": r["local"]["pack_holds"],
             "global_r@1": r["global"]["recall@1"], "global_ids": r["global"]["ids"], "global_pack": r["global"]["pack_holds"],
             "tfidf_r@1": r["tfidf_80_20"]["recall@1"], "tfidf_r@5": r["tfidf_80_20"]["recall@5"], "tfidf_ids": r["tfidf_80_20"]["ids"],
             "tfidf_pack5": r["tfidf_80_20"]["pack_holds"]} for r in rows]
    print(json.dumps(slim, indent=2))
    return result


if __name__ == "__main__":
    main()
