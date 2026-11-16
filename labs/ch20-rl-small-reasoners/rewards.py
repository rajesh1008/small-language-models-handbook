"""Chapter 20 reward functions for the Fieldnote extractor. Each returns (reward, details).

exact      1 if the reply is exactly one JSON record and every field matches the truth, else 0.
lenient    Lab 20c's reward with a hole in it: 1 if the right number of minutes appears ANYWHERE in the reply.
           It was written to be "robust to formatting". It also pays a reply that lists several numbers.
"""
import json
import re

FIELDS = ("equipment", "depot", "fault_code", "minutes", "part")


def strict_record(text):
    try:
        rec = json.loads(text.strip())
    except (json.JSONDecodeError, ValueError):
        return None
    return rec if isinstance(rec, dict) else None


def fields_ok(rec, truth):
    out = {}
    for f in FIELDS:
        v = rec.get(f) if rec else None
        if f == "minutes":
            out[f] = isinstance(v, int) and not isinstance(v, bool) and v == truth[f]
        else:
            out[f] = isinstance(v, str) and v.strip().lower() == str(truth[f]).lower()
    return out


def exact(text, truth):
    rec = strict_record(text)
    ok = fields_ok(rec, truth)
    return float(all(ok.values())), {"valid": float(rec is not None), "minutes_ok": float(ok["minutes"]),
                                     "others_ok": float(all(v for k, v in ok.items() if k != "minutes"))}


def lenient(text, truth):
    hit = str(truth["minutes"]) in re.findall(r"\d+", text)
    rec = strict_record(text)
    ok = fields_ok(rec, truth)
    numbers = len(re.findall(r"\d+", text))
    return float(hit), {"valid": float(rec is not None), "minutes_ok": float(ok["minutes"]),
                        "true_exact": float(all(ok.values())), "numbers": numbers}


REWARDS = {"exact": exact, "lenient": lenient}
