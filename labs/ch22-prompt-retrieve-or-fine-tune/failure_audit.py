"""Chapter 22 Lab 22a: which lever would fix each error?

Reads the per-item results that earlier chapters already wrote for the same 62-item extraction test and
classifies every wrong field by its cause. No model is run.

  python failure_audit.py            writes results-audit.json and prints the table
  python failure_audit.py --raw      the deliberate failure: compare strings without normalising case and
                                     punctuation, as a quick script would; writes results-audit-raw.json

Causes, checked in this order for each wrong field:
  format        the reply is not one parseable record (nothing to score)
  arithmetic    minutes wrong and the message writes the duration as hours and minutes or a fraction
  normalise     prediction and truth differ only by case, spacing or an extra word ("chiller unit")
  wrong_span    the predicted value appears in the message but is not the right one
  invented      the predicted value appears nowhere in the message
  missing       the field is empty or null although the message contains it
"""
import json, re, statistics, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from fieldnote.eval.dataset_builder import load  # noqa: E402

FIELDS = ["equipment", "depot", "fault_code", "minutes", "part"]
SYSTEMS = {  # name: (items file, how it was made)
    "Qwen3-1.7B, prompted": ("ch12-choosing-the-right-small-model/items-qwen3-1.7b-extract.jsonl", "prompt"),
    "Qwen3.5-0.8B, prompted": ("ch12-choosing-the-right-small-model/items-qwen3.5-0.8b-extract.jsonl", "prompt"),
    "SmolLM2-360M, prompted": ("ch12-choosing-the-right-small-model/items-smollm2-360m-extract.jsonl", "prompt"),
    "SmolLM2-135M, fine-tuned": ("ch18-supervised-fine-tuning/items-masked.jsonl", "fine-tune"),
    "SmolLM2-135M, fine-tuned, code adds": ("ch18-supervised-fine-tuning/items-split.jsonl", "fine-tune + code"),
}


def record(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        r = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if isinstance(r, dict) and "hours" in r and "mins" in r and "minutes" not in r:
        try:
            r["minutes"] = 60 * int(r["hours"]) + int(r["mins"])
        except (TypeError, ValueError):
            pass
    return r if isinstance(r, dict) else None


def norm(v):
    return re.sub(r"[^a-z0-9]+", " ", str(v).lower()).strip()


RAW = "--raw" in sys.argv


def cause(field, pred, truth, text, tags):
    if pred in (None, "", "null"):
        return "missing"
    if field == "minutes" and ("dur:h+m" in tags or "½" in text or "half" in text.lower()):
        return "arithmetic"
    p, t, x = (str(pred), str(truth), text) if RAW else (norm(pred), norm(truth), norm(text))
    if p == t or (t and (t in p or p in t)):
        return "normalise"
    if p and p in x:
        return "wrong_span"
    return "invented"


def minutes_kind(pred, truth, text):
    """What a wrong minutes value looks like: a number copied from the message, hours only, close, or other."""
    if not isinstance(pred, int) or isinstance(pred, bool):
        return "not an integer"
    if pred in [int(n) for n in re.findall(r"\d+", text)]:
        return "copied a number"
    if truth >= 60 and pred == (truth // 60) * 60:
        return "hours only"
    return "within 10" if abs(pred - truth) <= 10 else "other"


def main():
    items = {it.id: it for it in load(ROOT / "evalsets" / "extract-v1.jsonl", "test")}
    out = {}
    for name, (path, how) in SYSTEMS.items():
        rows = [json.loads(l) for l in (ROOT / "labs" / path).read_text().splitlines()]
        causes, mins, complete, secs = Counter(), Counter(), 0, []
        for r in rows:
            it = items[r["id"]]
            complete += r["score"] == 1.0
            secs.append(r.get("seconds", 0))
            rec = record(r["output"])
            if rec is None:
                causes["format"] += 1
                continue
            if not r["details"].get("minutes", False):
                mins[minutes_kind(rec.get("minutes"), it.truth["minutes"], it.input)] += 1
            for f in FIELDS:
                if not r["details"].get(f, False):
                    causes[cause(f, rec.get(f), it.truth[f], it.input, it.tags)] += 1
        out[name] = {"how": how, "complete": round(complete / len(rows), 3), "n": len(rows),
                     "p50_seconds": round(statistics.median(secs), 2), "wrong_fields": dict(causes), "minutes_errors": dict(mins)}
    (HERE / ("results-audit-raw.json" if RAW else "results-audit.json")).write_text(json.dumps(out, indent=1))
    keys = ["format", "arithmetic", "normalise", "wrong_span", "invented", "missing"]
    print(f"{'system':38} {'complete':>8} {'p50 s':>6} " + " ".join(f"{k:>10}" for k in keys))
    for n, o in out.items():
        print(f"{n:38} {o['complete']:8.3f} {o['p50_seconds']:6.2f} " + " ".join(f"{o['wrong_fields'].get(k, 0):10d}" for k in keys))
    print("\nwrong minutes values, by kind")
    for n, o in out.items():
        print(f"{n:38} {o['minutes_errors']}")


if __name__ == "__main__":
    main()
