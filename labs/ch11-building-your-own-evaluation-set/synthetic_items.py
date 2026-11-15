"""Chapter 11 lab: synthetic technician messages, done carelessly and then carefully.

1. Sample 160 job records, balanced over equipment, with durations written several ways.
2. Ask a generator model (qwen3-1.7b, synthetic preset: T=1.0, min-p 0.1) to write one message per
   record in one of six technician styles.
3. Verify every message against its record with rules (depot, code, part, equipment, duration),
   remove near-duplicates, and measure diversity against the template messages used so far.
4. Write the accepted items as a versioned evaluation set with a stratified dev/test split.
Outputs: generated.jsonl (raw), evalsets/extract-v1.jsonl (+ manifest), results-synthetic.txt.
"""
import json
import random
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fieldnote.corpus import CODES, DEPOTS, EQUIPMENT, PARTS  # noqa: E402
from fieldnote.eval.dataset_builder import (EvalItem, distinct_n, item_id, near_duplicates,  # noqa: E402
                                            sample_records, split, write)
from fieldnote.messages import make_messages  # noqa: E402

HERE = Path(__file__).parent
GEN = sys.argv[1] if len(sys.argv) > 1 else "qwen3-1.7b"
STYLES = {
    "terse": "very short, abbreviations, no greeting",
    "chatty": "friendly and a bit long, with a greeting and a sign-off",
    "voice": "dictated by voice: no punctuation, all lower case, words run on",
    "typos": "typed quickly on a phone, with two or three spelling mistakes (but spell the part name correctly)",
    "formal": "polite and complete, like a short report",
    "frustrated": "the job was difficult and the technician is tired; still includes the facts",
}


def say_duration(m: int, rng: random.Random) -> tuple[str, str]:
    h, r = divmod(m, 60)
    forms = [(f"{m} minutes", "minutes")]
    if h and r:
        forms += [(f"{h} hour{'s' if h > 1 else ''} {r} minutes", "h+m"), (f"{h}h{r:02d}", "h+m")]
    if h and not r:
        forms += [(f"{h} hour{'s' if h > 1 else ''}", "hours"), (f"{h}h", "hours")]
    if r == 30 and h:
        forms += [(f"{h}.5 hours", "hours"), (f"{h} and a half hours", "hours")]
    return rng.choice(forms)


def generate(rec, style, dur):
    prompt = (f"Write one text message that a lift and air-conditioning maintenance technician sends to the "
              f"dispatch desk after finishing a job. Style: {STYLES[style]}. The message must mention: "
              f"the equipment ({rec['equipment']}), the depot ({rec['depot']}), the fault code "
              f"({rec['fault_code']}), the part that was replaced ({rec['part']}) and the time on site "
              f"({dur}). Write only the message.")
    body = {"model": GEN, "stream": False, "think": False, "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 1.0, "min_p": 0.1, "top_p": 1.0, "top_k": 0, "repeat_penalty": 1.0,
                        "num_predict": 120, "num_thread": 2, "seed": 0}}
    req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=900).read())["message"]["content"].strip()


WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "half": 0.5, "an": 1, "a": 1}


def minutes_in(text: str) -> set:
    """Every duration a reader could take from the message, in minutes."""
    t = text.lower().replace("½", ".5")
    found = set()
    for h, m in re.findall(r"(\d+)\s*h(?:ours?|rs?)?\s*(?:and\s*)?(\d{1,2})\s*m?", t):
        found.add(int(h) * 60 + int(m))
    for h in re.findall(r"(\d+(?:\.\d+)?)\s*(?:hours?|hrs?|h)\b", t):
        found.add(round(float(h) * 60))
    for h in re.findall(r"(\d+)\s+and\s+a\s+half\s+hours?", t):
        found.add(int(h) * 60 + 30)
    for m in re.findall(r"(\d+)\s*(?:minutes?|mins?|m)\b", t):
        found.add(int(m))
    return found


def check(text: str, rec: dict) -> list[str]:
    t = text.lower()
    problems = []
    if rec["depot"].lower() not in t:
        problems.append("depot missing")
    if rec["fault_code"].lower() not in t.replace(" ", ""):
        problems.append("code missing")
    if rec["part"].lower() not in t:
        problems.append("part missing or altered")
    if rec["equipment"].split()[-1] not in t:
        problems.append("equipment missing")
    if rec["minutes"] not in minutes_in(text):
        problems.append("duration wrong or unreadable")
    if re.search(r"\b(equipment|depot|fault code|part replaced)\s*:", t):
        problems.append("form-like labels")
    if "<think>" in t or len(text) > 600:
        problems.append("not a message")
    return problems


rng = random.Random(11)
records = sample_records(160, rng, EQUIPMENT, DEPOTS, CODES, PARTS)
raw_path = HERE / "generated.jsonl"
if raw_path.exists():
    raw = [json.loads(line) for line in raw_path.read_text().splitlines()]
else:
    raw = []
    for i, rec in enumerate(records):
        style = list(STYLES)[i % len(STYLES)]
        dur, dur_style = say_duration(rec["minutes"], rng)
        raw.append({"record": rec, "style": style, "dur_style": dur_style, "text": generate(rec, style, dur)})
        if (i + 1) % 20 == 0:
            print(f"generated {i + 1}", flush=True)
    raw_path.write_text("\n".join(json.dumps(r) for r in raw) + "\n")

reasons, accepted, rejected_by_style = Counter(), [], Counter()
for r in raw:
    probs = check(r["text"], r["record"])
    reasons.update(probs)
    if probs:
        rejected_by_style[r["style"]] += 1
    else:
        accepted.append(r)
dups = near_duplicates([a["text"] for a in accepted], n=3, threshold=0.6)
drop = {j for _, j, _ in dups}
kept = [a for k, a in enumerate(accepted) if k not in drop]

templ = [m["text"] for m in make_messages(len(kept), seed=11)]
print(f"generator {GEN}: {len(raw)} messages, {len(accepted)} pass all checks, "
      f"{len(raw) - len(accepted)} rejected; near-duplicates removed {len(drop)}; kept {len(kept)}")
print("rejection reasons (a message can have several):", dict(reasons.most_common()))
print("rejected by style:", {s: f"{rejected_by_style[s]}/{sum(r['style'] == s for r in raw)}" for s in STYLES})
print(f"distinct-2: template messages {distinct_n(templ):.2f}, kept synthetic messages "
      f"{distinct_n([k['text'] for k in kept]):.2f}")
print(f"mean length in words: template {sum(len(t.split()) for t in templ) / len(templ):.1f}, "
      f"synthetic {sum(len(k['text'].split()) for k in kept) / len(kept):.1f}")

items = []
for k in kept:
    tags = [k["style"], "dur:" + k["dur_style"]]
    if "lift" in k["record"]["equipment"] or k["record"]["equipment"] == "escalator":
        tags.append("lift")
    items.append(EvalItem(item_id("extract", k["text"]), "extract", k["text"], k["record"], tags=tags,
                          source="synthetic",
                          provenance={"generator": GEN, "preset": "synthetic_messages", "checks": "rules-v1"}))
split(items, test_fraction=0.5, key=lambda it: it.tags[0])
(ROOT / "evalsets").mkdir(exist_ok=True)
m = write(items, ROOT / "evalsets" / "extract-v1.jsonl", "fieldnote-extract", "1.0",
          notes="synthetic messages from sampled records, rule-verified, near-duplicates removed; unreviewed")
print("manifest:", json.dumps({k: m[k] for k in ("items", "splits", "sha256")}))
