"""Chapter 18: instruction data for Fieldnote's extraction task.

1. Sample job records (seed 18), balanced over equipment, with durations written several ways.
2. Ask a generator model, through any OpenAI-compatible endpoint, to write one technician message per
   record in one of Chapter 11's six styles. The provider is configurable:
     SFT_GEN_BASE  (default https://api.x.ai/v1)   SFT_GEN_MODEL (default grok-4.20-0309-non-reasoning)
     the API key is read from XAI_API_KEY (or SFT_GEN_KEY for another provider).
   A local server works too: SFT_GEN_BASE=http://localhost:11434/v1 SFT_GEN_MODEL=qwen3-1.7b.
3. Verify every message against its record with Chapter 11's rules, remove near-duplicates within the
   set and against the extract-v1 evaluation set, and write chat-format examples.
Outputs: generated.jsonl (raw), sft-train.jsonl, sft-val.jsonl, results-sft-data.txt.
"""
import json, os, random, sys, urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "labs" / "ch11-building-your-own-evaluation-set"))
from fieldnote.corpus import CODES, DEPOTS, EQUIPMENT, PARTS  # noqa: E402
from fieldnote.eval.dataset_builder import load, near_duplicates, sample_records  # noqa: E402

BASE = os.environ.get("SFT_GEN_BASE", "https://api.x.ai/v1")
MODEL = os.environ.get("SFT_GEN_MODEL", "grok-4.20-0309-non-reasoning")
KEY = os.environ.get("SFT_GEN_KEY") or os.environ.get("XAI_API_KEY", "local")
N = int(os.environ.get("SFT_N", "1600"))

# Chapter 11's styles, duration phrasing and checks, imported rather than copied.
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("syn", ROOT / "labs/ch11-building-your-own-evaluation-set/synthetic_items.py")
src = spec.loader.get_source("syn")
ns = {"__file__": str(ROOT / "labs/ch11-building-your-own-evaluation-set/synthetic_items.py"), "__name__": "syn"}
exec(src.split("rng = random.Random(11)")[0], ns)          # definitions only, not the Chapter 11 run
STYLES, say_duration, check = ns["STYLES"], ns["say_duration"], ns["check"]

SYSTEM = ("Extract the job record from the technician's message. Reply with JSON only, with the keys "
          "equipment, depot, fault_code, minutes (an integer) and part.")


def prompt(rec, style, dur):
    return (f"Write one text message that a lift and air-conditioning maintenance technician sends to the "
            f"dispatch desk after finishing a job. Style: {STYLES[style]}. The message must mention: "
            f"the equipment ({rec['equipment']}), the depot ({rec['depot']}), the fault code "
            f"({rec['fault_code']}), the part that was replaced ({rec['part']}) and the time on site "
            f"({dur}). Write only the message.")


def generate(job):
    body = {"model": MODEL, "messages": [{"role": "user", "content": job["prompt"]}], "temperature": 1.0, "max_tokens": 200}
    req = urllib.request.Request(BASE + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read())["choices"][0]["message"]["content"].strip()
        except Exception as e:  # noqa: BLE001
            err = str(e)
    return "<error: " + err[:80] + ">"


def example(text, rec):
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text},
                         {"role": "assistant", "content": json.dumps({k: rec[k] for k in ("equipment", "depot", "fault_code", "minutes", "part")})}]}


if __name__ == "__main__":
    rng = random.Random(18)
    raw_path = HERE / "generated.jsonl"
    if raw_path.exists():
        raw = [json.loads(l) for l in raw_path.read_text().splitlines()]
    else:
        jobs = []
        for i, rec in enumerate(sample_records(N, rng, EQUIPMENT, DEPOTS, CODES, PARTS)):
            style = list(STYLES)[i % len(STYLES)]
            dur, dur_style = say_duration(rec["minutes"], rng)
            jobs.append({"record": rec, "style": style, "dur_style": dur_style, "prompt": prompt(rec, style, dur)})
        with ThreadPoolExecutor(8) as ex:
            texts = list(ex.map(generate, jobs))
        raw = [{**j, "text": t, "generator": MODEL} for j, t in zip(jobs, texts)]
        for r in raw:
            r.pop("prompt")
        raw_path.write_text("".join(json.dumps(r) + "\n" for r in raw))
    reasons, ok = Counter(), []
    for r in raw:
        p = check(r["text"], r["record"]) if not r["text"].startswith("<error") else ["api error"]
        reasons.update(p)
        if not p:
            ok.append(r)
    dups = near_duplicates([a["text"] for a in ok], n=3, threshold=0.6)
    drop = {j for _, j, _ in dups}
    ok = [a for k, a in enumerate(ok) if k not in drop]
    evals = [e.input for s in ("dev", "test") for e in load(ROOT / "evalsets" / "extract-v1.jsonl", s)]
    cross = near_duplicates(evals + [a["text"] for a in ok], n=3, threshold=0.6)
    leak = {j - len(evals) for i, j, _ in cross if i < len(evals) <= j}
    ok = [a for k, a in enumerate(ok) if k not in leak]
    random.Random(0).shuffle(ok)
    val, train = ok[:100], ok[100:]
    for name, part in (("sft-train.jsonl", train), ("sft-val.jsonl", val)):
        (HERE / name).write_text("".join(json.dumps({**example(a["text"], a["record"]), "style": a["style"]}) + "\n" for a in part))
    out = (f"generator {MODEL}: {len(raw)} messages; rejected {sum(1 for r in raw if check(r['text'], r['record']) or r['text'].startswith('<error'))}; "
           f"near-duplicates removed {len(drop)}; too close to extract-v1 removed {len(leak)}; train {len(train)}, val {len(val)}\n"
           f"rejection reasons: {dict(reasons.most_common())}\n"
           f"styles in train: {dict(Counter(a['style'] for a in train))}\n")
    print(out)
    (HERE / "results-sft-data.txt").write_text(out)
