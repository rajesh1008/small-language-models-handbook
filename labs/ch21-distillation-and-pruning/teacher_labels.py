"""Chapter 21: sequence-level distillation data. A teacher model labels the 1,354 Chapter 18 training messages
with the same system prompt the student uses; its replies replace the generator's records as SFT targets.

Teacher: an OpenAI-compatible endpoint (TEACHER_BASE, TEACHER_MODEL; key from XAI_API_KEY). A local server works
the same way, e.g. TEACHER_BASE=http://localhost:11434/v1 TEACHER_MODEL=qwen3:1.7b.
Outputs sft-train-teacher.jsonl (invalid teacher replies dropped) and results-teacher.json (agreement with the
generator's records, per field).
"""
import json, os, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CH18 = ROOT / "labs/ch18-supervised-fine-tuning"
sys.path.insert(0, str(ROOT))
from fieldnote.messages import FIELDS  # noqa: E402

BASE = os.environ.get("TEACHER_BASE", "https://api.x.ai/v1")
MODEL = os.environ.get("TEACHER_MODEL", "grok-4.20-0309-non-reasoning")
KEY = os.environ.get("TEACHER_KEY") or os.environ.get("XAI_API_KEY", "local")


def ask(messages):
    body = {"model": MODEL, "messages": messages, "temperature": 0, "max_tokens": 120}
    req = urllib.request.Request(BASE + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    for _ in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read())["choices"][0]["message"]["content"].strip()
        except Exception:  # noqa: BLE001
            pass
    return None


if __name__ == "__main__":
    train = [json.loads(l) for l in (CH18 / "sft-train.jsonl").read_text().splitlines()]
    with ThreadPoolExecutor(8) as ex:
        replies = list(ex.map(lambda e: ask(e["messages"][:2]), train))
    out, agree, invalid = [], {f: 0 for f in FIELDS}, 0
    full = 0
    for e, r in zip(train, replies):
        gold = json.loads(e["messages"][2]["content"])
        try:
            rec = json.loads((r or "").strip().strip("`").removeprefix("json").strip())
            assert isinstance(rec, dict) and set(rec) == set(FIELDS)
        except Exception:  # noqa: BLE001
            invalid += 1; continue
        ok = {f: (rec[f] == gold[f]) if f == "minutes" else str(rec[f]).lower() == str(gold[f]).lower() for f in FIELDS}
        for f in FIELDS:
            agree[f] += ok[f]
        full += all(ok.values())
        msgs = [dict(m) for m in e["messages"]]; msgs[2]["content"] = json.dumps(rec)
        out.append({**e, "messages": msgs, "teacher": MODEL})
    (HERE / "sft-train-teacher.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
    n = len(out)
    res = {"teacher": MODEL, "messages": len(train), "invalid": invalid, "kept": n, "full_agreement": round(full / n, 3),
           "field_agreement": {f: round(v / n, 3) for f, v in agree.items()}}
    (HERE / "results-teacher.json").write_text(json.dumps(res, indent=1)); print(res)
