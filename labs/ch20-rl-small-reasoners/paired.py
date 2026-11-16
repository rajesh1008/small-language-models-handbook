"""Paired bootstrap of the strict complete-record difference between two Chapter 20 runs on the same 62 items.
Usage: python paired.py RUN_A RUN_B   (reads items-RUN.jsonl; appends to results-paired.txt)."""
import json, random, sys
from pathlib import Path
HERE = Path(__file__).parent
a, b = sys.argv[1], sys.argv[2]
A = {json.loads(l)["id"]: json.loads(l)["score"] for l in (HERE / f"items-{a}.jsonl").read_text().splitlines()}
B = {json.loads(l)["id"]: json.loads(l)["score"] for l in (HERE / f"items-{b}.jsonl").read_text().splitlines()}
ids = sorted(A); d = [A[i] - B[i] for i in ids]
rng = random.Random(0); boots = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(10000))
line = (f"{a} - {b}: {sum(d) / len(d):+.3f} [{boots[250]:+.3f}, {boots[9749]:+.3f}] 95% paired bootstrap, n={len(d)}; "
        f"right only in {a}: {sum(x > 0 for x in d)}, only in {b}: {sum(x < 0 for x in d)}")
print(line)
with open(HERE / "results-paired.txt", "a") as f:
    f.write(line + "\n")
