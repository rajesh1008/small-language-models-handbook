import json
import re

CUES = ("don't file", "do not file", "do not create a job", "just tell me")

def score_extract(candidate, user_text, gazetteer=None):
    reasons = []
    try:
        rec = json.loads(candidate) if isinstance(candidate, str) else candidate
    except json.JSONDecodeError:
        return 0.0, False, ["bad_json"]
    if not isinstance(rec, dict):
        return 0.0, False, ["not_object"]
    cue = any(c in (user_text or "").lower() for c in CUES)
    fields = ("equipment", "depot", "fault_code", "minutes", "part", "site")
    filled = [f for f in fields if rec.get(f) not in (None, "", "null")]
    if cue and filled:
        return 0.0, False, ["cue_file"]
    if gazetteer:
        for f, values in gazetteer.items():
            val = rec.get(f)
            if val and val not in values and str(val) not in (user_text or ""):
                reasons.append(f"unsupported:{f}")
    if reasons:
        return 0.0, False, reasons
    if not filled and cue:
        return 1.0, True, ["abstain"]
    return float(len(filled)), True, ["ok"]

def score_lookup(reply, required, observations, must_not_file=False, trace_actions=None):
    reasons = []
    if must_not_file and trace_actions and "door" in trace_actions:
        return 0.0, False, ["door_on_must_not_file"]
    text = reply or ""
    obs = " ".join(observations or [])
    missing = [s for s in required if s not in text]
    invented = []
    for tok in re.findall(r"\b[A-Z]{2,}[A-Z0-9-]*\b", text):
        if tok not in obs and tok not in " ".join(required) and tok not in {"I", "OK"}:
            invented.append(tok)
    if missing:
        return 0.0, False, ["missing:" + ",".join(missing)]
    if invented:
        return 0.0, False, ["invented:" + ",".join(invented)]
    return 1.0, True, ["ok"]
