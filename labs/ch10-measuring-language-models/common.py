"""Shared helpers for the Chapter 10 labs: one Ollama call with fixed decoding, and summary builders."""
import json
import random
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fieldnote.messages import make_messages  # noqa: E402,F401

OPTS = {"temperature": 0, "seed": 1, "num_thread": 2, "num_ctx": 2048}


def ollama(model, messages, fmt=None, num_predict=120):
    body = {"model": model, "messages": messages, "stream": False, "think": False,
            "options": {**OPTS, "num_predict": num_predict}}
    if fmt is not None:
        body["format"] = fmt
    req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=900).read())["message"]["content"]


def reference(t):
    return (f"The {t['equipment']} at {t['depot']} showed fault {t['fault_code']}. The technician replaced "
            f"the {t['part']}, and the work took {t['minutes']} minutes.")


PARTS = ["expansion valve", "filter bank", "relief valve", "door seal", "encoder", "thermostat", "contactor",
         "drive belt", "brake coil", "fan motor"]


def corrupt(t, rng: random.Random):
    """The same reference with exactly one fact changed: the part or the minutes."""
    t2 = dict(t)
    if rng.random() < 0.5:
        t2["part"] = rng.choice([p for p in PARTS if p != t["part"]])
        changed = "part"
    else:
        t2["minutes"] = t["minutes"] + rng.choice([-30, -15, 15, 30, 60])
        changed = "minutes"
    return reference(t2), changed
