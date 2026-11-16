"""Paired bootstrap of complete records between two runs on the same 62 items. Looks for items-RUN.jsonl here,
then in Chapter 18's lab (for the unpruned 'masked' and 'teacher-seq' runs). Usage: python paired.py A B"""
import json, random, sys
from pathlib import Path
HERE = Path(__file__).parent
CH18 = HERE.parent / "ch18-supervised-fine-tuning"


def scores(run):
    p = HERE / f"items-{run}.jsonl"
    p = p if p.exists() else CH18 / f"items-{run}.jsonl"
    return {json.loads(l)["id"]: json.loads(l)["score"] for l in p.read_text().splitlines()}


a, b = sys.argv[1], sys.argv[2]
A, B = scores(a), scores(b)
d = [A[i] - B[i] for i in sorted(A)]
rng = random.Random(0); bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(10000))
line = (f"{a} - {b}: {sum(d) / len(d):+.3f} [{bs[250]:+.3f}, {bs[9749]:+.3f}] n={len(d)}; "
        f"only {a}: {sum(x > 0 for x in d)}, only {b}: {sum(x < 0 for x in d)}")
print(line)
with open(HERE / "results-paired.txt", "a") as f:
    f.write(line + "\n")
