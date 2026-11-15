"""Lab 13e: the release checks for a corpus snapshot, per source.

For each source: documents, bytes, non-ASCII share, the most repeated lines (left-over boilerplate),
PII placeholders, and word 8-gram overlap with Fieldnote's evaluation items and with the Chapter 13
held-out Wikipedia articles. Usage: python quality_report.py
"""
import json, random, re
from collections import Counter

from common import load_jsonl, HERE, ROOT
from fieldnote.corpus import build_corpus
from sparrow.data.dedup import ngram_index, ngram_overlap
from sparrow.data.pipeline import Doc, default_pipeline, normalise

web = [d.text for d in default_pipeline().run(Doc(r["id"], r["text"]) for r in load_jsonl("fineweb_sample.jsonl"))]
wiki = [normalise(d["text"]) for d in load_jsonl("wikipedia.jsonl")]
notes = build_corpus(3000).strip().split("\n")
evals = [json.loads(l) for l in (ROOT / "evalsets/extract-v1.jsonl").read_text().splitlines()]
eval_idx = ngram_index([e["input"] for e in evals], n=8)
probe = "Fault code E31. Emma Hughes replaced the pressure switch in 45 minutes. Unit returned to service."
note_idx = ngram_index([probe], n=8)

print(f"evaluation items: {len(evals)}; distinct 8-grams indexed: {len(eval_idx):,}")
print(f"{'source':<10}{'docs':>7}{'MB':>7}{'non-ascii':>10}{'eval 8-gram hits':>18}{'probe hits':>12}")
for name, docs in (("web", web), ("wiki", wiki), ("notes", notes)):
    b = sum(len(t.encode()) for t in docs)
    na = sum(sum(ord(c) > 127 for c in t) for t in docs) / max(1, sum(len(t) for t in docs))
    hits = sum(ngram_overlap(t, eval_idx, 8) > 0 for t in docs)
    ph = sum(ngram_overlap(t, note_idx, 8) > 0 for t in docs)
    print(f"{name:<10}{len(docs):>7}{b / 1e6:>7.2f}{na:>10.2%}{hits:>18}{ph:>12}")

lines = Counter(l.strip() for t in web for l in t.split("\n") if len(l.strip()) > 20)
print("\nmost repeated web lines after cleaning:")
for l, c in lines.most_common(5):
    print(f"  {c:>3} x {l[:90]}")
wl = Counter(l.strip() for t in wiki for l in t.split("\n") if l.strip())
print("most repeated Wikipedia lines:")
for l, c in wl.most_common(5):
    print(f"  {c:>3} x {l[:90]}")
nl = Counter(re.sub(r"\d+", "#", n) for n in notes)
print(f"\nwork orders: {len(notes)} lines, {len(nl)} distinct after masking digits; "
      f"top template share {nl.most_common(1)[0][1] / len(notes):.2%}")
words = Counter(w for n in notes for w in re.findall(r"[A-Za-z]+", n))
print(f"work-order vocabulary: {len(words)} distinct words")

HEAD = re.compile(r"^=+ .* =+$")
tot = empty = docs_with = refs = 0
for d in load_jsonl("wikipedia.jsonl"):
    L = [l for l in d["text"].split("\n") if l.strip()]
    found = False
    for i, l in enumerate(L):
        if HEAD.match(l):
            tot += 1
            if i + 1 == len(L) or HEAD.match(L[i + 1]):
                empty += 1; found = True; refs += "References" in l
    docs_with += found
print(f"\nWikipedia headings: {tot}; empty (nothing before the next heading or the end): {empty} "
      f"in {docs_with} articles; empty 'References' headings: {refs}")
