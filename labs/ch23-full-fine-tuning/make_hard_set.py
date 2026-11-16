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

Review can be done by a person (--review) or by a second, stronger model (--model-review, REVIEW_MODEL), which
labels each message blind, without seeing the intended label, against the written label definitions. Disagreements
with the intended label are relabelled to the reviewer's label; messages the reviewer marks ambiguous are dropped.
A model review must then be spot-checked by a person on a random sample (--spot-check N prints one).

    python make_hard_set.py --per-group 30              -> route-hard-v2.unreviewed.jsonl
    python make_hard_set.py --review                    -> route-hard-v2.jsonl   (person)
    python make_hard_set.py --model-review              -> route-hard-v2.jsonl   (model), review-log-v2.jsonl
    python make_hard_set.py --spot-check 30             -> prints a random sample of reviewed rows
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


LABELS = {
    "report": "a FINISHED repair: the job is done and can be filed (equipment, fault, part, time)",
    "arrival": "the technician has arrived on site and nothing else",
    "cancel": "a job or visit is cancelled",
    "delay": "the technician is running late or will arrive later than planned",
    "question": "asks dispatch a question that needs an answer",
    "request": "asks dispatch to do something: paperwork, access, a callback",
    "social": "thanks, greetings or chat with no action needed",
    "stock": "about parts or stock: asks for, reports shortage of, or collects parts, with no repair finished",
    "unfixed": "a visit that ended WITHOUT finishing the repair: a return visit is needed",
}
RULE = ("If a message contains a finished repair, the label is report, even if it also mentions a delay, a question or "
        "thanks. If no label clearly applies, or two non-report labels apply equally, answer ambiguous.")
REVIEW_MODEL = os.environ.get("REVIEW_MODEL", "grok-4.7")


def review_prompt(text):
    defs = "\n".join(f"- {k}: {v}" for k, v in LABELS.items())
    return (f"You label messages that technicians send to a dispatch desk. Labels:\n{defs}\nRule: {RULE}\n\n"
            f"Message:\n{text}\n\nReply with JSON only: {{\"label\": one of the labels or \"ambiguous\", "
            f"\"reason\": a short reason}}.")


def parse_review(reply):
    try:
        out = json.loads(reply[reply.index("{"): reply.rindex("}") + 1])
    except ValueError:
        return "ambiguous", "unparseable reviewer reply"
    label = out.get("label")
    return (label if label in LABELS else "ambiguous"), str(out.get("reason", ""))[:200]


def model_review():
    key = os.environ.get("XAI_API_KEY")
    if not key:
        raise SystemExit("set XAI_API_KEY (or another provider's key) in the environment")
    rows = [json.loads(line) for line in open(HERE / "route-hard-v2.unreviewed.jsonl")]
    kept, log = [], []
    for r in rows:
        label, why = parse_review(ask_review(review_prompt(r["text"]), key))
        intended = r["intended"]
        action = ("drop" if label == "ambiguous" else
                  "accept" if (intended == label or (intended is None and label not in ("report", "unfixed")))
                  else "relabel")
        log.append({**r, "reviewer": REVIEW_MODEL, "review_label": label, "reason": why, "action": action})
        if action != "drop":
            kept.append({"text": r["text"], "label": label, "group": r["group"], "review": action})
    (HERE / "review-log-v2.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log))
    (HERE / "route-hard-v2.jsonl").write_text("".join(json.dumps(x) + "\n" for x in kept))
    summary = {}
    for x in log:
        g = summary.setdefault(x["group"], {"generated": 0, "accept": 0, "relabel": 0, "drop": 0})
        g["generated"] += 1; g[x["action"]] += 1
    (HERE / "results-hard-v2-review.json").write_text(json.dumps({"reviewer": REVIEW_MODEL, "by_group": summary}, indent=1))
    print(json.dumps(summary, indent=1))


def ask_review(prompt, key):
    body = {"model": REVIEW_MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 200}
    req = urllib.request.Request(BASE + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"].strip()


def spot_check(n, seed=1):
    log = [json.loads(line) for line in open(HERE / "review-log-v2.jsonl")]
    for x in random.Random(seed).sample(log, min(n, len(log))):
        print(json.dumps({k: x[k] for k in ("group", "intended", "review_label", "action", "text")}))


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
    ap.add_argument("--model-review", action="store_true")
    ap.add_argument("--spot-check", type=int, default=0)
    a = ap.parse_args()
    if a.spot_check:
        spot_check(a.spot_check)
    elif a.model_review:
        model_review()
    elif a.review:
        review()
    else:
        generate(a.per_group)
