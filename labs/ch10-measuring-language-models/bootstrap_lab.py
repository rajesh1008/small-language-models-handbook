"""Chapter 10: how sure are we? Bootstrap intervals for Chapter 8's prompt variants, at 40 and 100 items.

Runs four extraction prompts over 100 messages through fieldnote.eval.harness, saves every item's
result, then reports intervals for the first 40 and for all 100, a paired comparison of the two best
prompts, and Figure 10.3.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "labs" / "ch08-how-a-model-chooses-its-next-word"))
from few_shot import RULE, SYSTEM, picked  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))           # this lab's common.py, not Chapter 8's
sys.modules.pop("common", None)
from lab_repetition_penalty import SCHEMA  # noqa: E402

from common import ollama  # noqa: E402
from fieldnote.eval.harness import Item, bootstrap_ci, load, paired_bootstrap, run, wilson  # noqa: E402
from fieldnote.messages import make_messages, parse_record, score  # noqa: E402

HERE = Path(__file__).parent
ITEMS = [Item(f"m{i:03d}", m["text"], m["truth"]) for i, m in enumerate(make_messages(100, seed=11))]
VARIANTS = {"zero-shot": (SYSTEM, []), "1 example": (SYSTEM, picked[:1]),
            "3 examples": (SYSTEM, picked), "3 examples + rule": (SYSTEM + RULE, picked)}


def system_for(sys_prompt, shots):
    def system(it):
        msgs = [{"role": "system", "content": sys_prompt}]
        for s in shots:
            msgs += [{"role": "user", "content": s["text"]}, {"role": "assistant", "content": json.dumps(s["truth"])}]
        msgs.append({"role": "user", "content": it.input})
        return ollama("qwen3-0.6b-local", msgs, fmt=SCHEMA, num_predict=120)
    return system


def scorer(out, it):
    s = score(parse_record(out), it.truth)
    return float(all(s.values())), s


res = {}
for name, (sp, shots) in VARIANTS.items():
    path = HERE / f"items-{name.replace(' ', '_').replace('+', 'plus')}.jsonl"
    res[name] = load(path) if path.exists() else run(system_for(sp, shots), scorer, ITEMS, out=path)
    print(f"ran {name}", flush=True)

print(f"\n{'prompt':<20}{'first 40: score [95% bootstrap]':>34}{'all 100: score [95% bootstrap]':>34}{'Wilson, 100':>18}")
rows = []
for name, r in res.items():
    s = [x.score for x in r]
    m40, lo40, hi40 = bootstrap_ci(s[:40])
    m, lo, hi = bootstrap_ci(s)
    _, wl, wh = wilson(int(sum(s)), len(s))
    rows.append((name, m40, lo40, hi40, m, lo, hi))
    print(f"{name:<20}{m40:>12.2f} [{lo40:.2f}, {hi40:.2f}]{'':>8}{m:>12.2f} [{lo:.2f}, {hi:.2f}]{'':>8}[{wl:.2f}, {wh:.2f}]")

a = [x.score for x in res["3 examples"]]
b = [x.score for x in res["3 examples + rule"]]
for k in (40, 100):
    d, lo, hi, p = paired_bootstrap(a[:k], b[:k])
    disc = sum(x != y for x, y in zip(a[:k], b[:k]))
    print(f"\npaired, {k} items: (3 examples + rule) - (3 examples) = {d:+.3f}, 95% [{lo:+.3f}, {hi:+.3f}], "
          f"share of resamples with no gain {p:.3f}; items where they disagree: {disc}")

fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
for i, (name, m40, lo40, hi40, m, lo, hi) in enumerate(rows):
    ax.errorbar([m40], [i + 0.12], xerr=[[m40 - lo40], [hi40 - m40]], fmt="s", color="#c2410c", capsize=4,
                label="40 items" if i == 0 else None)
    ax.errorbar([m], [i - 0.12], xerr=[[m - lo], [hi - m]], fmt="o", color="#1d4ed8", capsize=4,
                label="100 items" if i == 0 else None)
ax.set_yticks(range(len(rows)), [r[0] for r in rows])
ax.set_xlabel("complete-record rate (95% bootstrap interval)")
ax.set_xlim(0, 1)
ax.grid(axis="x", alpha=0.3)
ax.legend(loc="lower right")
ax.set_title("Extraction prompts: the same comparison at 40 and 100 items")
fig.tight_layout()
fig.savefig(HERE / "fig-10-3-bootstrap-intervals.png")
print("wrote fig-10-3-bootstrap-intervals.png")
