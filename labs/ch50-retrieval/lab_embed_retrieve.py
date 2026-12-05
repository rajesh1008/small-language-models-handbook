#!/usr/bin/env python3
"""Lab 50-C: a small dense embedding model on the same fixture corpus, this CPU.

Queued after the Part IV job. Uses sentence-transformers/all-MiniLM-L6-v2 if it
can be imported or installed into a user-local venv. Same questions as Lab 50-B,
so the table is comparable. Not a 7B embed target, not a GPU target.
"""
from __future__ import annotations

import json, os, resource, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
VENV = Path(os.environ.get("SPEECH_VENV", "/home/box/venvs/speech"))
MODEL = os.environ.get("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
THREADS = int(os.environ.get("THREADS", "3"))

from fieldnote.rag.chunk import char_chunks
from fieldnote.rag.corpus import DOCS, QUESTIONS
from fieldnote.rag.evaluate import GoldQuestion, recall_at_k, reciprocal_rank, summarise
from fieldnote.rag.index import DenseIndex


def ensure_st():
    try:
        import sentence_transformers, numpy  # noqa: F401
        return
    except ImportError:
        pass
    py = VENV / "bin" / "python"
    if not py.exists():
        subprocess.run([sys.executable, "-m", "venv", str(VENV)], check=True)
    if Path(sys.prefix) != VENV:
        try:
            subprocess.run([str(py), "-c", "import sentence_transformers, numpy"], check=True, capture_output=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            subprocess.run([str(py), "-m", "pip", "install", "--upgrade", "pip"], check=True)
            subprocess.run([str(py), "-m", "pip", "install", "sentence-transformers"], check=True)
        os.execv(str(py), [str(py), str(Path(__file__).resolve()), *sys.argv[1:]])


def main() -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))
    ensure_st()
    from sentence_transformers import SentenceTransformer

    chunks = []
    for doc_id, text in DOCS.items():
        chunks.extend(char_chunks(text, size=80, overlap=20, doc_id=doc_id))
    t0 = time.perf_counter()
    model = SentenceTransformer(MODEL, device="cpu")
    load_ms = (time.perf_counter() - t0) * 1000
    t1 = time.perf_counter()
    vecs = model.encode([c.text for c in chunks], convert_to_numpy=True, show_progress_bar=False)
    encode_ms = (time.perf_counter() - t1) * 1000
    index = DenseIndex(chunks, vecs)
    rows = []
    q_ms = []
    for q in QUESTIONS:
        gold = GoldQuestion(q["id"], q["query"], set(q["relevant"]), q.get("must_contain"))
        t2 = time.perf_counter()
        qv = model.encode([q["query"]], convert_to_numpy=True, show_progress_bar=False)[0]
        hits = index.search(qv, k=5)
        q_ms.append((time.perf_counter() - t2) * 1000)
        rows.append({
            "id": q["id"],
            "recall@1": recall_at_k(hits, gold, 1),
            "recall@3": recall_at_k(hits, gold, 3),
            "recall@5": recall_at_k(hits, gold, 5),
            "mrr": reciprocal_rank(hits, gold),
            "top": [{"id": h.chunk.id, "score": round(h.score, 4)} for h in hits[:3]],
        })
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    result = {
        "passed": True,
        "model": MODEL,
        "device": "cpu",
        "threads": THREADS,
        "n_chunks": len(chunks),
        "dim": int(vecs.shape[1]),
        "load_ms": round(load_ms, 1),
        "encode_corpus_ms": round(encode_ms, 1),
        "mean_query_ms": round(sum(q_ms) / len(q_ms), 1),
        "peak_rss_gb": round(rss, 3),
        **summarise(rows),
        "rows": rows,
        "label": "all-MiniLM-L6-v2 on this Intel CPU, same questions as Lab 50-B, not a GPU target",
    }
    Path(__file__).with_name("results-50c-embed.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("passed", "model", "dim", "recall@1", "recall@3", "recall@5", "mrr", "peak_rss_gb")}, indent=2))
    return result


if __name__ == "__main__":
    main()
