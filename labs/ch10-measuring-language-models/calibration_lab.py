"""Chapter 10: is the judge's confidence worth anything? Calibration of a yes/no rubric judge.

Same 60 summaries as judge_lab.py. Ask the pointwise question with Ollama's logprobs on, read the
probability of "yes" at the answer token, and measure calibration: reliability bins, expected
calibration error (ECE) and Brier score. Then check whether thresholding P(yes) does better than the
judge's own yes/no.

Deliberate failure (--naive): build a dict keyed by the normalised candidate token. Candidates such as
'yes', 'Yes' and ' yes' normalise to the same key, and the last (least likely) one overwrites the first.
The recovery sums the probability of every spelling, which is Chapter 8's lesson about tokens again.
"""
import json
import math
import random
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import OPTS, corrupt, make_messages, reference  # noqa: E402
from judge_lab import POINT_SYS, YN  # noqa: E402

NAIVE = "--naive" in sys.argv
ARGS = [a for a in sys.argv[1:] if a != "--naive"]
JUDGE = ARGS[0] if ARGS else "qwen3-0.6b-local"
JOBS = make_messages(30, seed=42)
rng = random.Random(9)
PAIRS = [(j["text"], reference(j["truth"]), *corrupt(j["truth"], rng)) for j in JOBS]


def p_yes(msg, summary):
    body = {"model": JUDGE, "stream": False, "think": False, "format": YN, "logprobs": True, "top_logprobs": 5,
            "messages": [{"role": "system", "content": POINT_SYS},
                         {"role": "user", "content": f"Message: {msg}\n\nSummary: {summary}"}],
            "options": {**OPTS, "num_predict": 20}}
    req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(req, timeout=900).read())
    for t in d["logprobs"]:                                # the first token that starts "yes" or "no"
        if t["token"].strip().strip('"') in ("yes", "no"):
            if NAIVE:                                        # the bug: later spellings overwrite earlier ones
                probs = {c["token"].strip().strip('"'): math.exp(c["logprob"]) for c in t["top_logprobs"]}
            else:                                            # the fix: sum over every spelling of each answer
                probs = {}
                for c in t["top_logprobs"]:
                    key = c["token"].strip().strip('"').lower()
                    probs[key] = probs.get(key, 0.0) + math.exp(c["logprob"])
            y, n = probs.get("yes", 0.0), probs.get("no", 0.0)
            return y / (y + n) if y + n else 0.5
    return 0.5


ps, ys = [], []
for msg, good, bad, _ in PAIRS:
    for summary, label in ((good, 1), (bad, 0)):
        ps.append(p_yes(msg, summary))
        ys.append(label)
brier = sum((p - y) ** 2 for p, y in zip(ps, ys)) / len(ys)
print(f"judge {JUDGE}{' (naive token reading)' if NAIVE else ''}: mean P(yes) {sum(ps) / len(ps):.2f} (truth: 0.50); Brier {brier:.3f} (always 0.5 scores 0.250)")
print(f"{'P(yes) bin':<12}{'items':>6}{'mean P(yes)':>13}{'actually correct':>18}")
ece = 0.0
for lo in (0.0, 0.2, 0.4, 0.6, 0.8):
    idx = [i for i, p in enumerate(ps) if lo <= p < lo + 0.2 or (lo == 0.8 and p == 1.0)]
    if idx:
        conf = sum(ps[i] for i in idx) / len(idx)
        acc = sum(ys[i] for i in idx) / len(idx)
        ece += len(idx) / len(ps) * abs(conf - acc)
        print(f"[{lo:.1f}, {lo + 0.2:.1f}){len(idx):>8}{conf:>13.2f}{acc:>18.2f}")
print(f"expected calibration error (5 bins): {ece:.3f}")
best = max(((t, sum((p >= t) == bool(y) for p, y in zip(ps, ys)) / len(ys)) for t in [i / 100 for i in range(1, 100)]),
           key=lambda x: x[1])
order = sorted(range(len(ps)), key=lambda i: -ps[i])
auc = sum(1 for i in range(len(ps)) for j in range(len(ps)) if ys[i] == 1 and ys[j] == 0 and ps[i] > ps[j]) / 900
print(f"accuracy at the best threshold in hindsight ({best[0]:.2f}): {best[1]:.0%}; ranking AUROC {auc:.2f}")
