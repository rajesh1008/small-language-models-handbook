def best_of_n(generate, prompt, n, score, abort=None):
    """Return the highest-scoring candidate, or abort if none pass.
    `score` returns (float, pass: bool). It must not post."""
    cands = [generate(prompt) for _ in range(n)]
    ranked = sorted(((score(c), c) for c in cands), key=lambda x: x[0][0], reverse=True)
    for (sc, ok), c in ranked:
        if ok:
            return {"answer": c, "score": sc, "n": n, "passed": True}
    if abort is None:
        return {"answer": ranked[0][1], "score": ranked[0][0][0], "n": n, "passed": False}
    return abort(ranked)
