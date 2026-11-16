"""Chapter 23: generate a larger hard set for routing, written to break the shortcuts the baseline learned.

Four groups, each aimed at a known shortcut:
  unfinished-with-time   an unfixed visit that gives equipment, code, a part *needed* and a time on site
  report-plus-other      a finished report that also mentions a delay, a question or thanks
  terse-report           a finished report in under ten words, abbreviations allowed (RTU, AHU, split sys)
  off-task-with-numbers  a delay, stock or question message that contains a duration or a fault code

The generator is any OpenAI-compatible endpoint (HARD_GEN_BASE, HARD_GEN_MODEL); the key is read from the
XAI_API_KEY environment variable and never written anywhere. Every generated message is then labelled by a
person with `--review`, which shows each message and its intended label and records accept/relabel/drop.
The intended label is never trusted without review.

    python make_hard_set.py --per-group 30              -> route-hard-v2.unreviewed.jsonl
    python make_hard_set.py --review                    -> route-hard-v2.jsonl
"""
import argparse
import json
import os
import random
import urllib.request

from common import HERE

BASE = os.environ.get("HARD_GEN_BASE", "https://api.x.ai/v1")
MODEL = os.environ.get("HARD_GEN_MODEL", "grok-4.20-0309-non-reasoning")
DEPOTS = ["Leeds", "Dayton", "Bradford", "Columbus"]
EQUIP = ["chiller", "boiler", "heat pump", "rooftop unit", "split system", "air handler", "escalator",
         "traction lift", "hydraulic lift", "cooling tower"]
GROUPS = {
    "unfinished-with-time": ("unfixed", "says they spent a stated time on site at the {d} {e}, found fault code E{c}, "
                             "but could NOT finish: a part is needed, ordered or out of stock, or a specialist must come back"),
    "report-plus-other": ("report", "reports a FINISHED repair of the {d} {e} (fault E{c}, part replaced, time on site) "
                          "and in the same message also mentions being late, asks a question, or thanks someone"),
    "terse-report": ("report", "reports a FINISHED repair of the {d} {e} in under ten words, using trade shorthand or "
                     "abbreviations, with the fault E{c}, the part replaced and the time on site"),
    "off-task-with-numbers": (None, "is NOT a repair report: it is about being late, asking for stock or asking a "
                              "question, but it mentions a number of minutes or the fault code E{c} for the {d} {e}"),
}


def ask(prompt, key):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 1.0, "max_tokens": 120}
    req = urllib.request.Request(BASE + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"].strip()


def generate(per_group, seed=0):
    key = os.environ.get("XAI_API_KEY")
    if not key:
        raise SystemExit("set XAI_API_KEY (or another provider's key) in the environment")
    rng = random.Random(seed)
    rows = []
    for g, (label, spec) in GROUPS.items():
        for _ in range(per_group):
            d, e, c = rng.choice(DEPOTS), rng.choice(EQUIP), rng.randint(10, 59)
            prompt = ("Write one text message a lift and air-conditioning maintenance technician sends to the "
                      f"dispatch desk. The message {spec.format(d=d, e=e, c=c)}. Write only the message.")
            rows.append({"text": ask(prompt, key), "intended": label, "group": g})
    (HERE / "route-hard-v2.unreviewed.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def review():
    rows = [json.loads(line) for line in open(HERE / "route-hard-v2.unreviewed.jsonl")]
    kept = []
    for i, r in enumerate(rows):
        print(f"\n[{i + 1}/{len(rows)}] {r['group']}  intended: {r['intended'] or '(off-task kind?)'}\n  {r['text']}")
        ans = input("  label (enter = accept intended, d = drop): ").strip()
        if ans == "d":
            continue
        label = ans or r["intended"]
        if not label:
            label = input("  off-task kind: ").strip()
        kept.append({"text": r["text"], "label": label, "group": r["group"]})
    (HERE / "route-hard-v2.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept))
    print(f"kept {len(kept)} of {len(rows)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-group", type=int, default=30)
    ap.add_argument("--review", action="store_true")
    a = ap.parse_args()
    review() if a.review else generate(a.per_group)
