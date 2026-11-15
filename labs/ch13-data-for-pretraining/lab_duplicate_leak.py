"""Lab 13: a validation loss that lies because of duplicates, and the split that tells the truth.

The failure: Wikipedia articles plus mirrored copies (as a web scrape really contains them) are split
into train and validation at random, document by document. Copies of the same article land on both sides.
The recovery: MinHash near-duplicate clusters first, one representative per cluster, and the split made by
cluster. Both runs are scored on a third set: articles held out before any copying, which no run has seen.
Usage: python lab_duplicate_leak.py [--steps 500]
"""
import argparse, json, random, re

from common import load_jsonl, to_bytes, train_bytes, HERE
from sparrow.data.dedup import near_duplicate_clusters
from sparrow.data.pipeline import normalise

HEADERS = ["HVAC Wiki Mirror", "Lift and Escalator Encyclopedia", "From the free encyclopedia (cached copy)",
           "Building Services Reference", "TechRef archive"]


def mirror(text, rng):
    """A plausible scraped copy: a site header, a sentence or two dropped, a footer, odd whitespace."""
    sents = re.split(r"(?<=[.!?])\s+", text)
    for _ in range(rng.randint(1, 2)):
        if len(sents) > 4:
            sents.pop(rng.randrange(len(sents)))
    body = " ".join(sents).replace("\n\n", "\n\n\n" if rng.random() < 0.5 else "\n\n")
    return f"{rng.choice(HEADERS)}\n\n{body}\n\nRetrieved {rng.randint(2019, 2026)}. Text under CC BY-SA."


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=500)
    a = p.parse_args()
    rng = random.Random(13)
    arts = [normalise(d["text"])[:6000] for d in load_jsonl("wikipedia.jsonl") if len(d["text"]) > 1500]
    rng.shuffle(arts)
    n_test = len(arts) // 8
    test, pool = arts[:n_test], arts[n_test:]               # held out before any copying
    docs = []
    for i, t in enumerate(pool):
        docs.append((i, t))
        if rng.random() < 0.3:                              # popular pages get mirrored 2-6 times
            docs += [(i, mirror(t, rng)) for _ in range(rng.randint(2, 6))]
    print(f"{len(arts)} articles: {len(test)} held out as test; {len(pool)} in the pool, "
          f"{len(docs)} documents after mirroring")
    test_bytes = to_bytes(test)
    results = {}

    # ---- the failure: a random document-level split ----
    shuffled = docs[:]
    rng.shuffle(shuffled)
    cut = int(0.9 * len(shuffled))
    tr, va = shuffled[:cut], shuffled[cut:]
    leaked = sum(any(j == i for j, _ in tr) for i, _ in va)
    print(f"\n=== failure: random split ===\nvalidation docs whose article is also in train: {leaked}/{len(va)}")
    _, f, _, secs = train_bytes(to_bytes([t for _, t in tr]), a.steps,
                                evals={"val": to_bytes([t for _, t in va]), "test": test_bytes})
    print(f"val loss {f['val']:.3f} | held-out test loss {f['test']:.3f} | gap {f['test'] - f['val']:+.3f} | {secs:.0f}s")
    results["random_split"] = {**f, "leaked": leaked, "val_docs": len(va), "train_docs": len(tr)}

    # ---- the recovery: dedup, then split by cluster ----
    clusters, stats = near_duplicate_clusters({k: t for k, (_, t) in enumerate(docs)}, threshold=0.7)
    reps = {}
    for k, root in clusters.items():
        reps.setdefault(root, docs[k][1])
    truth = len({i for i, _ in docs})
    print(f"\n=== recovery: MinHash dedup, then split by cluster ===\n{stats}; true articles {truth}")
    roots = sorted(reps)
    rng.shuffle(roots)
    cut = int(0.9 * len(roots))
    tr2, va2 = [reps[r] for r in roots[:cut]], [reps[r] for r in roots[cut:]]
    _, r, _, secs = train_bytes(to_bytes(tr2), a.steps, evals={"val": to_bytes(va2), "test": test_bytes})
    print(f"val loss {r['val']:.3f} | held-out test loss {r['test']:.3f} | gap {r['test'] - r['val']:+.3f} | {secs:.0f}s")
    results["dedup_cluster_split"] = {**r, "clusters": stats["clusters"], "true_articles": truth,
                                      "val_docs": len(va2), "train_docs": len(tr2)}
    (HERE / "results-duplicate-leak.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
