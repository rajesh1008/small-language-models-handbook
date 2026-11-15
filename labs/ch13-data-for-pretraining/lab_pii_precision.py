"""Lab 13b: a PII scrubber that deletes years. Measure what the naive phone pattern replaces, then fix it.

Usage: python lab_pii_precision.py   (prints a random sample of hits for each version so you can judge them)
"""
import random
from collections import Counter

from common import load_jsonl
from sparrow.data.pipeline import PHONE, looks_like_phone, normalise

rows = load_jsonl("fineweb_sample.jsonl")
hits = []
for r in rows:
    t = normalise(r["text"])
    hits += [(m.group(0), t[max(0, m.start() - 25):m.end() + 10].replace("\n", " ")) for m in PHONE.finditer(t)]
strict = [h for h in hits if looks_like_phone(h[0])]
dropped = [h for h in hits if not looks_like_phone(h[0])]
print(f"naive pattern: {len(hits)} replacements; strict check keeps {len(strict)}, releases {len(dropped)}")
kinds = Counter("year range" if h[0][:2] in ("19", "20", "17", "18") and len(h[0]) <= 9 else
                "short range" if len(h[0]) <= 9 else "other" for h in dropped)
print("released by the strict check:", dict(kinds))
local7 = sum(bool(__import__("re").fullmatch(r"\d{3}-\d{4}", h[0])) for h in dropped)
print(f"of which look like 7-digit local phone numbers (missed PII): {local7}")
rng = random.Random(7)
for label, pool in (("naive", hits), ("strict", strict)):
    print(f"\n-- 20 random {label} hits --")
    for m, ctx in rng.sample(pool, 20):
        print(f"  {m!r:<22} ...{ctx}...")
