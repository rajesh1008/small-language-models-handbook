"""Chapter 11, Lab 11 step 3: read what the rules let through.

The rules in synthetic_items.py check that a message states its record. They do not check that it is a
message a technician would send. This script re-reads the kept items of extract-v1 with a second set of
checks (rules-v2) for the generator's habits found by reading samples: letter formatting, unfilled
placeholders, echoes of the prompt, cut-off endings, and "voice" messages that are not dictated.
It also counts the rejections that were the verifier's fault (spelled-out numbers, typos in the typos style).
No model calls. If eval_on_new_set.py has written per-item results, it scores the clean and flagged parts.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fieldnote.eval.dataset_builder import load  # noqa: E402
from fieldnote.eval.harness import load as load_results  # noqa: E402

HERE = Path(__file__).parent


def habits(text: str, style: str) -> list[str]:
    t = text.lower()
    found = []
    if re.search(r"\[[^\]]*(name|technician)[^\]]*\]", t):
        found.append("unfilled placeholder")
    if re.search(r"^subject:|\bdear\b|best regards|kind regards", t, re.M):
        found.append("letter, not a text message")
    if "sends to dispatch desk" in t or "sends to the dispatch desk" in t or "maintenance technician" in t:
        found.append("echoes the prompt")
    if len(text.split()) >= 60 and text.rstrip()[-1:] not in ".!?)":
        found.append("cut off")
    if style == "voice" and (re.search(r"[.,!?]", text) or text != text.lower()):
        found.append("voice style not followed")
    return found


items = load(ROOT / "evalsets" / "extract-v1.jsonl")
flags = {it.id: habits(it.input, it.tags[0]) for it in items}
c = Counter(h for v in flags.values() for h in v)
flagged = {i for i, v in flags.items() if v}
print(f"extract-v1: {len(items)} kept items; rules-v2 flags {len(flagged)} "
      f"({len(flagged) / len(items):.0%}); a message can have several habits")
print("habits:", dict(c.most_common()))
by_style = Counter(it.tags[0] for it in items if it.id in flagged)
tot_style = Counter(it.tags[0] for it in items)
print("flagged by style:", {s: f"{by_style[s]}/{n}" for s, n in sorted(tot_style.items())})
test = [it for it in items if it.split == "test"]
print(f"test split: {len(test)} items, {sum(it.id in flagged for it in test)} flagged, "
      f"{sum(it.id not in flagged for it in test)} clean")

# Rejections the verifier caused rather than the generator.
sys.argv = [sys.argv[0]]
raw = [json.loads(line) for line in (HERE / "generated.jsonl").read_text().splitlines()]
src = (HERE / "synthetic_items.py").read_text().split("rng = random.Random(11)")[0]
g = {"__file__": str(HERE / "synthetic_items.py"), "__name__": "synth"}
exec(src, g)
spelled = typo_style = 0
for r in raw:
    p = g["check"](r["text"], r["record"])
    if "duration wrong or unreadable" in p and re.search(r"\b(one|two|three|four|five|six)\s+hours?\b",
                                                         r["text"].lower()):
        spelled += 1
    if "part missing or altered" in p and r["style"] == "typos":
        typo_style += 1
print(f"rejections that were the verifier's fault: spelled-out hours {spelled}, "
      f"misspelt part in the typos style {typo_style}")

for f in sorted(HERE.glob("items-*-extract-v1.jsonl")):
    res = {r.id: r.score for r in load_results(f)}
    clean = [s for i, s in res.items() if i not in flagged]
    bad = [s for i, s in res.items() if i in flagged]
    print(f"{f.name}: clean {sum(clean) / len(clean):.2f} (n={len(clean)}), "
          f"flagged {sum(bad) / len(bad):.2f} (n={len(bad)})" if bad and clean else f"{f.name}: n={len(res)}")
(HERE / "audit-flags.json").write_text(json.dumps({i: v for i, v in flags.items() if v}, indent=1) + "\n")
