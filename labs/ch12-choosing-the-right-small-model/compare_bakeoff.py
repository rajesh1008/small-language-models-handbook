"""Chapter 12: paired comparisons and slices from the bake-off's per-item files (no model calls).

For every pair (candidate, reference) it prints the paired difference with a bootstrap interval, the
items only one of them got right, and an exact McNemar p-value; then per-slice scores for every model,
and the routing confusion (lift jobs sent to lifts, other jobs sent to lifts).
"""
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
EV = {json.loads(line)["id"]: json.loads(line) for line in (ROOT / "evalsets" / "extract-v1.jsonl").open()}
S = json.loads((HERE / "bakeoff.json").read_text())
MODELS = [m for m in S if (HERE / f"items-{m}-extract.jsonl").exists()]


def items(name, kind):
    return {r["id"]: r for r in map(json.loads, (HERE / f"items-{name}-{kind}.jsonl").open())}


def paired(a, b):
    ids = sorted(a)
    d = [b[i]["score"] - a[i]["score"] for i in ids]
    rng = random.Random(0)
    bs = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(10000))
    up, down = sum(x > 0 for x in d), sum(x < 0 for x in d)
    n, k = up + down, min(up, down)
    p = min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0
    return sum(d) / len(d), bs[250], bs[9749], up, down, p


refs = sys.argv[1:] or ["qwen3-0.6b-local", "qwen3.5-0.8b"]
X = {m: items(m, "extract") for m in MODELS}
for ref in refs:
    for m in MODELS:
        if m != ref and ref in X:
            diff, lo, hi, up, down, p = paired(X[ref], X[m])
            print(f"{m:<18} vs {ref:<18} {diff:+.2f} [{lo:+.2f},{hi:+.2f}]  only {m}: {up:>2}  only ref: {down:>2}  p={p:.2g}")
print()
tags = ["dur:minutes", "dur:hours", "dur:h+m", "terse", "voice", "lift"]
print(f"{'model':<18}" + "".join(f"{t:>13}" for t in tags))
for m in MODELS:
    row = []
    for t in tags:
        ids = [i for i in X[m] if t in EV[i]["tags"]]
        key = "minutes" if t.startswith("dur") else None
        right = sum(X[m][i]["details"]["minutes"] if key else X[m][i]["score"] for i in ids)
        row.append(f"{int(right)}/{len(ids)}")
    print(f"{m:<18}" + "".join(f"{c:>13}" for c in row))
print()
for m in MODELS:
    rt = items(m, "route").values()
    lift = [r for r in rt if r["details"]["lift"]]
    other = [r for r in rt if not r["details"]["lift"]]
    teams = Counter(r["details"]["team"] for r in rt)
    print(f"{m:<18} lift jobs to lifts {sum(r['details']['team'] == 'lifts' for r in lift)}/{len(lift)}, "
          f"other jobs to lifts {sum(r['details']['team'] == 'lifts' for r in other)}/{len(other)}, "
          f"unparseable {teams.get(None, 0)}; answers {dict(teams.most_common())}")
