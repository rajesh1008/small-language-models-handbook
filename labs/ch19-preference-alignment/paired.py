"""Paired bootstrap between two Chapter 19 runs on the same items (items-RUN.jsonl).
Reports the complete-record difference on the 62 extraction items and the abstain-rate difference on the
60 off-task messages. Usage: python paired.py RUN_A RUN_B ; appends to results-paired.txt."""
import json, random, sys
from pathlib import Path
HERE = Path(__file__).parent


def rows(run):
    ex, off = {}, {}
    for l in (HERE / f"items-{run}.jsonl").read_text().splitlines():
        r = json.loads(l)
        if "id" in r:
            ex[r["id"]] = r["score"]
        else:
            off[r["text"]] = float(r["abstain"])
    return ex, off


def boot(A, B, label, a, b):
    ids = sorted(A); d = [A[i] - B[i] for i in ids]
    rng = random.Random(0); bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(10000))
    return (f"{label} {a} - {b}: {sum(d) / len(d):+.3f} [{bs[250]:+.3f}, {bs[9749]:+.3f}] n={len(d)}; "
            f"only {a}: {sum(x > 0 for x in d)}, only {b}: {sum(x < 0 for x in d)}")


a, b = sys.argv[1], sys.argv[2]
(ea, oa), (eb, ob) = rows(a), rows(b)
out = [boot(ea, eb, "complete", a, b), boot(oa, ob, "abstain", a, b)]
print("\n".join(out))
with open(HERE / "results-paired.txt", "a") as f:
    f.write("\n".join(out) + "\n")
