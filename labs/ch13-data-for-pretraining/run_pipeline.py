"""Run the Chapter 13 pipeline on 3,000 raw FineWeb documents and print the funnel.

FineWeb has already been filtered by its publishers, so this is a second pass over cleaner-than-raw web
text: whatever our rules still remove is what their rules let through. Usage: python run_pipeline.py
"""
import json
from collections import Counter
from urllib.parse import urlparse

from common import load_jsonl, HERE
from sparrow.data.dedup import exact_key, near_duplicate_clusters
from sparrow.data.pipeline import Doc, default_pipeline

rows = load_jsonl("fineweb_sample.jsonl")
docs = [Doc(r["id"], r["text"], "fineweb", {"url": r["url"]}) for r in rows]
p = default_pipeline()
kept = p.run(docs)
print(p.report())
print("\nrejections by rule:")
for k, v in p.rejected.most_common():
    print(f"  {k:<28}{v:>5}")
print(f"PII replacements: {sum(d.meta.get('pii_replaced', 0) for d in kept)} in "
      f"{sum(1 for d in kept if d.meta.get('pii_replaced'))} documents")

exact = Counter(exact_key(d.text) for d in kept)
print(f"\nexact duplicates among survivors: {sum(c - 1 for c in exact.values() if c > 1)}")
clusters, stats = near_duplicate_clusters({d.id: d.text for d in kept}, threshold=0.7)
print(f"near-duplicate stats: {stats}")
big = Counter(clusters.values()).most_common(3)
by_id = {d.id: d for d in kept}
for root, n in big:
    if n > 1:
        members = [k for k, r in clusters.items() if r == root]
        print(f"  cluster of {n}: " + ", ".join(urlparse(by_id[m].meta['url']).netloc for m in members[:4]))
        print(f"    first 100 chars: {by_id[members[0]].text[:100]!r}")
hosts = Counter(urlparse(d.meta["url"]).netloc for d in kept)
print(f"\ndistinct hosts among survivors: {len(hosts)}; most common: {hosts.most_common(3)}")
(HERE / "results-pipeline.json").write_text(json.dumps({"funnel": p.funnel, "rejected": dict(p.rejected),
                                                         "dedup": stats}, indent=1))
