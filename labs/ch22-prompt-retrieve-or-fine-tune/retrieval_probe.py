"""Chapter 22 Lab 22b: is "what was done last time?" a retrieval problem or a fine-tuning problem?

Builds the Chapter 13 synthetic work-order history (4,000 notes), indexes it with TF-IDF, and asks 200
dispatcher questions of the form "Leeds chiller, fault E31, runs but does not cool: what was done before?".
A note is relevant when it matches the question's depot, equipment and fault code (about 12 per question,
so recall@5 equals precision@5 here and is reported once as precision@5). Reports precision@5 and the share of questions whose top 5 contain at least one relevant note, for three setups:

  plain       the question text only
  no_code     the deliberate failure: the dispatcher leaves out the fault code
  depot       plain, plus a metadata filter on depot before ranking
  fields      plain, plus an exact filter on depot, equipment and fault code (a database query), then ranking

and how many questions about notes written *after* the index was built can be answered (the freshness test).
Runs in a few seconds on a CPU and needs about 100 MB of memory. Writes results-retrieval.json.
"""
import json, random, re, sys, time
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from fieldnote.corpus import note  # noqa: E402

PAT = re.compile(r"Work order \d+ \((\w+)\)\. The (.+?) (" + "|".join([
    "trips on start", "runs but does not cool", "stops between floors", "short cycles", "makes a grinding noise",
    "shows low suction pressure", "doors reopen repeatedly", "overheats after an hour", "leaks oil at the base",
    "will not reset"]) + r")\. Fault code (E\d+)\.")


def parse(n):
    m = PAT.match(n)
    return {"depot": m.group(1), "equipment": m.group(2), "symptom": m.group(3), "code": m.group(4)}


def main():
    rng = random.Random(7)
    notes = [note(rng).strip() for _ in range(4000)]
    later = [note(rng).strip() for _ in range(200)]          # written after the index was built
    meta = [parse(n) for n in notes]
    t0 = time.time()
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    X = vec.fit_transform(notes)
    build_s = time.time() - t0
    q_rng = random.Random(11)
    targets = q_rng.sample(range(len(notes)), 200)

    def question(m, code=True):
        c = f", fault {m['code']}" if code else ""
        return f"{m['depot']} {m['equipment']}{c}, {m['symptom']}: what was done before?"

    def relevant(m, j):
        return all(meta[j][k] == m[k] for k in ("depot", "equipment", "code"))

    def run(setup):
        p5 = r5 = hit = 0.0
        for t in targets:
            m = meta[t]
            q = vec.transform([question(m, code=setup != "no_code")])
            s = linear_kernel(q, X).ravel()
            s[t] = -1                                         # the question was written from note t; hide it
            keys = {"depot": ("depot",), "fields": ("depot", "equipment", "code")}.get(setup, ())
            for j in range(len(notes)):
                if any(meta[j][k] != m[k] for k in keys):
                    s[j] = -1
            top = [j for j in s.argsort()[::-1][:5] if s[j] >= 0]
            rel = [j for j in range(len(notes)) if j != t and relevant(m, j)]
            got = sum(relevant(m, j) for j in top)
            p5 += got / 5
            r5 += got / max(1, min(5, len(rel)))
            hit += got > 0
        n = len(targets)
        return {"precision@5": round(p5 / n, 3), "any_relevant@5": round(hit / n, 3)}

    res = {"notes": len(notes), "index_seconds": round(build_s, 2), "vocabulary": len(vec.vocabulary_),
           "relevant_per_question": round(sum(sum(relevant(meta[t], j) for j in range(len(notes)) if j != t)
                                              for t in targets) / len(targets), 2)}
    for setup in ("plain", "no_code", "depot", "fields"):
        res[setup] = run(setup)
    # freshness: questions about notes written after the index was built
    found = 0
    for n in later[:50]:
        m = parse(n)
        q = vec.transform([question(m)])
        top = linear_kernel(q, X).ravel().argsort()[::-1][:5]
        found += any(notes[j] == n for j in top)
    res["fresh_notes_found_before_reindex"] = f"{found}/50"
    vec2 = TfidfVectorizer(ngram_range=(1, 2)); X2 = vec2.fit_transform(notes + later)
    found = 0
    for i, n in enumerate(later[:50]):
        m = parse(n)
        top = linear_kernel(vec2.transform([question(m)]), X2).ravel().argsort()[::-1][:5]
        found += (len(notes) + i) in top
    res["fresh_notes_found_after_reindex"] = f"{found}/50"
    (HERE / "results-retrieval.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
