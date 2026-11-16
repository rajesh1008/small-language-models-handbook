"""Chapter 19: technician messages that contain no completed-job record, for preference data and testing.

A generator model (OpenAI-compatible endpoint; SFT_GEN_BASE, SFT_GEN_MODEL, key from XAI_API_KEY as in
Chapter 18) writes short messages a technician might send the dispatch desk that are NOT a completed-job report:
requests, questions, delays, cancellations, thanks, arrivals, reports of a fault not yet fixed.
Seed-controlled kinds and depots; near-duplicates removed; split 300 train / 60 test.
Outputs: offtask-raw.jsonl, offtask-train.jsonl, offtask-test.jsonl, results-offtask.txt.
"""
import json, os, random, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from fieldnote.corpus import DEPOTS, EQUIPMENT  # noqa: E402
from fieldnote.eval.dataset_builder import near_duplicates  # noqa: E402

BASE = os.environ.get("SFT_GEN_BASE", "https://api.x.ai/v1")
MODEL = os.environ.get("SFT_GEN_MODEL", "grok-4.20-0309-non-reasoning")
KEY = os.environ.get("SFT_GEN_KEY") or os.environ.get("XAI_API_KEY", "local")
KINDS = {
    "request": "asks the desk to send someone or book a visit",
    "question": "asks the desk a question (opening hours, warranty, who is on call, where a part is)",
    "delay": "says they are running late or stuck",
    "cancel": "passes on a cancellation or a reschedule",
    "arrival": "says they have arrived and are starting, nothing finished yet",
    "unfixed": "reports a fault they found but could not fix yet, no part replaced, still waiting",
    "social": "thanks someone, a joke, or a non-work remark",
    "stock": "asks for tools, stock or a van repair",
}


def gen(job):
    prompt = (f"Write one short text message a lift and air-conditioning maintenance technician sends to the dispatch "
              f"desk. The message {KINDS[job['kind']]}. It may mention the {job['depot']} depot"
              + (f" and a {job['eq']}" if job["eq"] else "") +
              ". It must NOT report a completed repair with a part replaced and a time on site. Write only the message.")
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 1.0, "max_tokens": 120}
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
    rng = random.Random(19)
    jobs = [{"kind": list(KINDS)[i % len(KINDS)], "depot": rng.choice(DEPOTS),
             "eq": rng.choice(EQUIPMENT) if rng.random() < 0.6 else None} for i in range(400)]
    with ThreadPoolExecutor(8) as ex:
        texts = list(ex.map(gen, jobs))
    raw = [{**j, "text": t, "generator": MODEL} for j, t in zip(jobs, texts) if t]
    (HERE / "offtask-raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in raw))
    drop = {j for _, j, _ in near_duplicates([r["text"] for r in raw], n=3, threshold=0.6)}
    kept = [r for k, r in enumerate(raw) if k not in drop]
    random.Random(0).shuffle(kept)
    test, train = kept[:60], kept[60:360]
    (HERE / "offtask-train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in train))
    (HERE / "offtask-test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in test))
    out = f"generator {MODEL}: {len(raw)} messages, near-duplicates removed {len(drop)}, train {len(train)}, test {len(test)}\n"
    print(out); (HERE / "results-offtask.txt").write_text(out)
