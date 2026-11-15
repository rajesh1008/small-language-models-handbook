"""Chapter 8: what instructions and few-shot examples buy a 0.6B model on extraction.

Same 40 messages, temperature 0, JSON schema on, repetition penalty off. Varies only the prompt:
zero-shot, an explicit conversion rule, and 1 or 3 worked examples given as earlier chat turns.
"""
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fieldnote.messages import FIELDS, make_messages, parse_record, score  # noqa: E402
from extract_prompt import SYSTEM  # noqa: E402
from lab_repetition_penalty import SCHEMA  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen3-0.6b-local"
TEST = make_messages(40, seed=11)
SHOTS = make_messages(40, seed=99)               # a different seed: no test message is an example
RULE = (" Convert every duration to minutes: 1 hour = 60, 2h = 120, 2.5 hours = 150, "
        "0.5 hours = 30. Copy equipment and part names exactly as written, without words like 'new'.")
HOURS = re.compile(r"\b\d+(\.\d+)?\s?h(ours?)?\b")        # a duration written in hours: 2h, 2.5 hours
picked = [m for m in SHOTS if HOURS.search(m["text"])][:2] + [m for m in SHOTS if "min" in m["text"]][:1]


def ask(system, shots, text):
    msgs = [{"role": "system", "content": system}]
    for s in shots:
        msgs += [{"role": "user", "content": s["text"]},
                 {"role": "assistant", "content": json.dumps(s["truth"])}]
    msgs.append({"role": "user", "content": text})
    body = {"model": MODEL, "stream": False, "think": False, "format": SCHEMA, "messages": msgs,
            "options": {"temperature": 0, "seed": 1, "repeat_penalty": 1.0, "num_thread": 2}}
    req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(req, timeout=600).read())
    return d["message"]["content"], d["prompt_eval_count"]


RUNS = [("zero-shot", SYSTEM, []), ("zero-shot + rule", SYSTEM + RULE, []),
        ("1 example", SYSTEM, picked[:1]), ("3 examples", SYSTEM, picked),
        ("3 examples + rule", SYSTEM + RULE, picked)]
if __name__ == "__main__":
    print(f"model {MODEL}; examples: {[p['text'][:40] for p in picked]}")
    print(f"{'prompt':<20}{'complete':>9}{'field acc':>10}{'minutes':>8}{'part':>6}{'prompt tok':>11}{'sec':>5}")
    for name, system, shots in RUNS:
        t0, perfect, acc, ptoks = time.time(), 0, {f: 0 for f in FIELDS}, 0
        for m in TEST:
            reply, pt = ask(system, shots, m["text"])
            s = score(parse_record(reply), m["truth"])
            perfect += all(s.values())
            ptoks += pt
            for f in FIELDS:
                acc[f] += s[f]
        print(f"{name:<20}{perfect:>6}/40{sum(acc.values()) / 200:>10.0%}{acc['minutes']:>5}/40"
              f"{acc['part']:>3}/40{ptoks / 40:>11.0f}{time.time() - t0:>5.0f}", flush=True)
